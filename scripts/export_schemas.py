import json
from pathlib import Path

from pydantic import BaseModel
from resume_agent import schemas


def main() -> None:
    output = Path("data/schemas")
    output.mkdir(parents=True, exist_ok=True)
    for name in dir(schemas):
        model = getattr(schemas, name)
        if isinstance(model, type) and issubclass(model, BaseModel) and model is not BaseModel:
            target = output / f"{name}.json"
            target.write_text(
                json.dumps(model.model_json_schema(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
