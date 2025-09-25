# infer.py
import argparse, os, cv2, numpy as np, torch, torchvision as tv
from PIL import Image
from torchvision import transforms

def to_gray_clahe(img: Image.Image):
    a = np.array(img)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    if a.dtype != np.uint8:
        a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    g = clahe.apply(a)
    g = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(g)

class FixedBottomCrop:
    def __init__(self, drop_ratio=0.3):
        self.drop_ratio = drop_ratio
    def __call__(self, img: Image.Image):
        a = np.array(img)
        h = a.shape[0]
        cut = int(h * (1 - self.drop_ratio))
        a = a[:cut, :]
        return Image.fromarray(a)

class SquarePad:
    def __init__(self, fill=0): self.fill = fill
    def __call__(self, img: Image.Image):
        w, h = img.size
        if w == h: return img
        size = max(w, h)
        pad_w = (size - w) // 2
        pad_h = (size - h) // 2
        padding = (pad_w, pad_h, size - w - pad_w, size - h - pad_h)
        return transforms.functional.pad(img, padding, fill=self.fill)

val_tf = transforms.Compose([
    transforms.Lambda(to_gray_clahe),
    FixedBottomCrop(0.3),
    SquarePad(fill=0),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])

# --------- 标签映射 - 保持与模型训练一致，但转换为显示标签 ---------
MODEL_IDX2CLASS = {0: "multi", 1: "single", 2: "none"}
DISPLAY_LABELS = {
    "multi": "poly-crystalline",      # 多晶
    "single": "single-crystalline",   # 单晶
    "none": "amorphous"               # 非晶
}
# --------- 标签映射 ---------
IDX2CLASS = {0: "poly-crystalline", 1: "single-crystalline", 2: "amorphous"}

def load_model(weights_path, device):
    # 与训练相同结构：resnet18 + 3 类
    model = tv.models.resnet18(weights=None)  # 推理无需下载预训练权重
    model.fc = torch.nn.Linear(model.fc.in_features, 3)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model

@torch.no_grad()
def predict_image(model, img_path, device):
    img = Image.open(img_path).convert("RGB")
    x = val_tf(img).unsqueeze(0).to(device)  # [1,3,256,256]
    logits = model(x)                        # [1,3]
    prob = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(prob.argmax())
    return pred_idx, prob

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="best_resnet18_diffraction_3cls.pth",
                        help="训练保存的权重路径")
    parser.add_argument("--image", type=str, required=True, help="待预测的图片路径")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    assert os.path.isfile(args.weights), f"找不到权重文件：{args.weights}"
    assert os.path.isfile(args.image),   f"找不到图片文件：{args.image}"

    device = torch.device(args.device)
    model = load_model(args.weights, device)

    pred_idx, prob = predict_image(model, args.image, device)
    print(f"Image: {args.image}")
    print(f"Pred : {IDX2CLASS[pred_idx]}")
    print("Probs:", {IDX2CLASS[i]: float(p) for i, p in enumerate(prob)})

if __name__ == "__main__":
    main() 
