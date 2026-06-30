import base64
import importlib.util
import json
import re
import sys
import urllib.error
import urllib.request
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

BBOX_RE = re.compile(r"<bbox>\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*</bbox>", re.IGNORECASE)
MAX_SIDE = 1600
MAX_BYTES = 4 * 1024 * 1024
PADDING = 0.10


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: Path):
    spec = importlib.util.spec_from_file_location("compasser_config", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载配置文件: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_name = getattr(module, "model_name", None)
    base_url = getattr(module, "base_url", None)
    apikey = getattr(module, "apikey", None)
    if not model_name or not base_url or not apikey:
        raise RuntimeError("配置文件必须包含 model_name、base_url、apikey")
    return model_name, base_url.rstrip("/"), apikey


def encode_image_for_api(image_path: Path):
    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")

    original_size = image.size
    work = image.copy()
    if max(work.size) > MAX_SIDE:
        work.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

    png_buffer = BytesIO()
    work.save(png_buffer, format="PNG", optimize=True)
    png_bytes = png_buffer.getvalue()
    if len(png_bytes) <= MAX_BYTES:
        return f"data:image/png;base64,{base64.b64encode(png_bytes).decode('utf-8')}", original_size

    for quality in (92, 85, 78, 70, 62, 54, 46, 38):
        jpeg_buffer = BytesIO()
        work.save(jpeg_buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
        jpeg_bytes = jpeg_buffer.getvalue()
        if len(jpeg_bytes) <= MAX_BYTES:
            return f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('utf-8')}", original_size

    while len(jpeg_bytes) > MAX_BYTES and min(work.size) > 512:
        next_size = (max(1, int(work.width * 0.85)), max(1, int(work.height * 0.85)))
        work = work.resize(next_size, Image.Resampling.LANCZOS)
        jpeg_buffer = BytesIO()
        work.save(jpeg_buffer, format="JPEG", quality=42, optimize=True, progressive=True)
        jpeg_bytes = jpeg_buffer.getvalue()

    return f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('utf-8')}", original_size


def call_grounding_api(model_name: str, base_url: str, apikey: str, image_url: str, prompt: str) -> str:
    grounding_prompt = (
        f"{prompt}\n"
        "请只输出目标区域的 bounding box 坐标，格式为 <bbox>x1 y1 x2 y2</bbox>。"
        "坐标使用 1000x1000 归一化坐标，不要输出其他文字。"
    )
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": grounding_prompt},
                ],
            }
        ],
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {apikey}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API 请求失败: HTTP {exc.code} {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"API 请求失败: {exc.reason}") from exc

    try:
        return result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"API 响应格式异常: {result}") from exc


def parse_bbox(text: str):
    match = BBOX_RE.search(text.strip())
    if not match:
        raise RuntimeError(f"未在模型返回中找到 <bbox>x1 y1 x2 y2</bbox>: {text}")
    x1, y1, x2, y2 = [int(value) for value in match.groups()]
    x1, x2 = sorted((max(0, min(999, x1)), max(0, min(999, x2))))
    y1, y2 = sorted((max(0, min(999, y1)), max(0, min(999, y2))))
    if x2 <= x1 or y2 <= y1:
        raise RuntimeError(f"bbox 无效: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def normalized_to_pixels(bbox, width: int, height: int):
    x1, y1, x2, y2 = bbox
    left = int(x1 * width / 1000)
    top = int(y1 * height / 1000)
    right = int(x2 * width / 1000)
    bottom = int(y2 * height / 1000)

    pad_x = int((right - left) * PADDING)
    pad_y = int((bottom - top) * PADDING)
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(width, right + pad_x)
    bottom = min(height, bottom + pad_y)
    if right <= left or bottom <= top:
        raise RuntimeError(f"换算后的像素 bbox 无效: {(left, top, right, bottom)}")
    return left, top, right, bottom


def binarize_image(image: Image.Image) -> Image.Image:
    grayscale = image.convert("L")
    histogram = grayscale.histogram()
    total = sum(histogram)
    sum_total = sum(value * count for value, count in enumerate(histogram))
    sum_background = 0
    weight_background = 0
    max_variance = -1
    threshold = 127

    for value, count in enumerate(histogram):
        weight_background += count
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += value * count
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if variance > max_variance:
            max_variance = variance
            threshold = value

    return grayscale.point(lambda pixel: 255 if pixel > threshold else 0, mode="1").convert("L")


def output_path_for(image_path: Path) -> Path:
    return image_path.with_name(f"{image_path.stem}_{uuid.uuid4().hex}_binary.png")


def main(image_abs_path: str, prompt: str, config_abs_path: str | None = None) -> str:
    image_path = Path(image_abs_path)
    if not image_path.is_absolute():
        raise ValueError("图片路径必须是绝对地址")
    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")

    config_path = Path(config_abs_path) if config_abs_path else project_root() / "config" / "config.py"
    if config_abs_path and not config_path.is_absolute():
        raise ValueError("配置文件路径必须是绝对地址")
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    model_name, base_url, apikey = load_config(config_path)
    image_url, original_size = encode_image_for_api(image_path)
    model_text = call_grounding_api(model_name, base_url, apikey, image_url, prompt+"确保图例所有内容都被框选，你可以适当外扩一些像素")
    pixel_bbox = normalized_to_pixels(parse_bbox(model_text), original_size[0], original_size[1])
    output_path = output_path_for(image_path)

    with Image.open(image_path) as raw:
        original = ImageOps.exif_transpose(raw).convert("RGB")
        crop = binarize_image(original.crop(pixel_bbox))
        crop.save(output_path)

    return str(output_path.resolve())


if __name__ == "__main__":
    try:
        if len(sys.argv) not in (3, 4):
            raise ValueError("用法: python vision_grounding.py <图片绝对地址> <提示词> [配置文件绝对地址]")
        config_arg = sys.argv[3] if len(sys.argv) == 4 else None
        print(main(sys.argv[1], sys.argv[2], config_arg))
    except Exception as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
