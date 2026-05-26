import os
import re
import subprocess
import json


def write_pipeline_file(user_input_name: str, index_name: str):
    file_name = f"{index_name}_pipeline.py"
    file_path = os.path.join("pipelines", file_name)

    os.makedirs("pipelines", exist_ok=True)

    pipeline_code = f'''# -*- coding: utf-8 -*-
from typing import List, Union, Generator, Iterator
from pydantic import BaseModel
import requests
import json

class Pipeline:
    class Valves(BaseModel):
        pass

    def __init__(self):
        self.name = {json.dumps(user_input_name)}
        self.valves = self.Valves()

    async def on_startup(self):
        print(f"on_startup:{{__name__}}")

    async def on_shutdown(self):
        print(f"on_shutdown:{{__name__}}")

    def pipe(
        self, user_message: str, model_id: str, messages: List[dict], body: dict
    ) -> Union[str, Generator, Iterator]:
        print(f"pipe:{{__name__}}")
        print(messages)
        print(user_message)

        API_URL = "http://host.docker.internal:8000/merge-and-answer"
        headers = {{"Content-Type": "application/json"}}
        payload = {{
            "question": user_message,
            "index_name": {json.dumps(index_name)},
            "history": messages
        }}

        print("Payload:", payload)

        try:
            r = requests.post(url=API_URL, json=payload, headers=headers, stream=False)
            r.raise_for_status()

            if body.get("stream"):
                for line in r.iter_lines():
                    line_data = line.decode('utf-8')
                    response_json = json.loads(line_data)
                    if "text" in response_json:
                        yield response_json["text"]
            else:
                response_json = r.json()
                if "text" in response_json:
                    return response_json["text"]
                return "No text in response"
        except Exception as e:
            print("Error:", e)
            return f"Error: {{e}}"
'''

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(pipeline_code)

    print(f"✅ Pipeline written to: {file_path}")
    try:
        subprocess.run(["docker", "restart", "pipelines"], check=True)
        print("🔁 Docker container 'pipelines' restarted.")
    except subprocess.CalledProcessError as e:
        print("❌ Failed to restart container:", e)

    return file_path
