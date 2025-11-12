from agvision.core.io.minio_integration import ensure_local_model, ModelSpec

# Make sure you uploaded this file in MinIO UI to: models/smoke/v1/hello.txt
p = ensure_local_model(ModelSpec(name="smoke", version="v1", filename="hello.txt"))
print("OK path:", p)
