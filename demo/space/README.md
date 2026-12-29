---
title: MedIDeno API
emoji: 🩻
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
---

Model API for the MedIDeno low-dose chest CT demo. Research use only, not for diagnosis.

Settings needed in the Space:

- Variable `MODEL_REPO`: the model repo that holds the contents of `demo/build/assets`.
- Secret `HF_TOKEN`: a token that can only read that repo.

Endpoints: `/predict` (GPU), `/predict_cpu`, `/health`.
