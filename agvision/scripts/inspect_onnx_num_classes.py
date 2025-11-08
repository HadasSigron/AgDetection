# inspect_onnx_num_classes.py
# Usage: python inspect_onnx_num_classes.py --model plantdoc_cls.onnx --imgsz 224
import argparse, numpy as np, onnxruntime as ort
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--imgsz", type=int, default=224)
    args = p.parse_args()
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    H = W = args.imgsz
    x = np.random.rand(1, 3, H, W).astype("float32")
    out = sess.run(None, {inp.name: x})
    logits = out[0]
    if logits.ndim == 2:
        C = int(logits.shape[1])
    elif logits.ndim == 1:
        C = int(logits.shape[0])
    else:
        C = int(logits.reshape(1, -1).shape[1])
    print(f"Output classes (C) = {C}")
if __name__ == "__main__":
    main()
