<div align="center">

# DeepVerify AI

**AI-powered deepfake video detection and visual analysis**

![Python](https://img.shields.io/badge/Python-3.9%2F3.10-3776AB?logo=python&logoColor=white)
![Django](https://img.shields.io/badge/Django-3.2-092E20?logo=django&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

</div>

**Portfolio maintainer:** Fatima Ali  
**University:** Middlesex University Dubai  
**Degree:** BSc Artificial Intelligence and Data Science

DeepVerify AI is a portfolio adaptation of a deep-learning application for detecting manipulated videos. It uses Django, TensorFlow/Keras (Xception) and OpenCV to process uploaded MP4 clips, extract faces from sampled frames, classify each face crop and display an overall model prediction alongside frame-level scores and visualisations.

## Project objective

As AI-generated media becomes more accessible, identifying potentially manipulated video content is increasingly important. This project explores the use of computer vision and deep learning to flag possible deepfakes and present the model's findings in an accessible web interface.

> **Project status:** This is an inference and web-interface demonstration based on the supplied project. The original implementation and media assets remain unchanged. A model prediction is not definitive proof that a video is real or fake. Training performance and deployment have not been independently verified.

---

## Application screenshots

The original screenshot references are retained exactly as supplied. These images are hosted externally on GitHub; no standalone screenshot files were included in the archive.

### Landing and video upload

<img width="930" height="528" alt="DeepDeception landing and upload UI" src="https://github.com/user-attachments/assets/de08f88b-68ed-4b93-a1d3-f8e63a95e48f" />

### Results, charts and model verdict

<img width="934" height="497" alt="DeepDeception results with confidence and charts" src="https://github.com/user-attachments/assets/45e96a9b-9650-44c8-a96f-1a76e41b5b2d" />

---

## Repository overview

| Area | Description |
|------|-------------|
| **Web interface** | Django project `deepfake_detector`, app `app`, templates under `templates/` |
| **Inference pipeline** | `app/views.py` — face detection (Haar cascade), frame capture, duplicate filtering (`ImageHash`), Xception preprocessing and prediction |
| **Pretrained model weights** | Downloaded at runtime from **Hugging Face Hub** (not stored in git) — see [Model](#model-and-training) |
| **Database** | SQLite by default (`db.sqlite3`); models for **newsletter emails** and **feedback** |
| **Deployment** | `Dockerfile`, **Gunicorn** and **WhiteNoise** for static files; deployment examples for **Railway** and similar hosts |

The supplied repository focuses on model inference and the web interface. Training notebooks and scripts are not included; the separately trained **`.h5`** model weights are referenced on Hugging Face.

---

## Main capabilities

- **Xception classification** — The pipeline resizes faces to **224×224**, applies Xception `preprocess_input` and interprets the second output score as the probability of the **fake** class (see `evaluate_frames` in `app/views.py`).
- **Face validation** — Samples the video to determine whether detectable faces are present before analysis.
- **Frame sampling and filtering** — Uses `frame_skip = 20`, face-size and brightness checks, and perceptual hashing to remove matching image hashes.
- **Results dashboard** — Shows the overall prediction, average score, real/fake frame counts and interactive **ApexCharts** visualisations. The results template also loads PDF/Excel export libraries.
- **Newsletter registration** — Collects email addresses using the `Email` model and `email_submission` API.
- **User feedback** — Stores star ratings, comments, page URLs and IP addresses using `Feedback` and `submit_feedback`.
- **Processing cancellation** — `POST/GET` to `cancel_processing/` sets a global flag intended to cancel longer processing jobs.
- **CPU-based inference** — TensorFlow is configured for CPU operation, limited threading and memory-cleanup helpers.

---

## Technology stack

| Layer | Technology |
|--------|------------|
| Framework | **Django 3.2** |
| Deep learning | **TensorFlow 2.10**, **Keras**, **Xception** |
| Vision | **OpenCV** (Haar frontal-face cascade), **Pillow**, **ImageHash** |
| Model delivery | **huggingface_hub** (`hf_hub_download`) |
| Server | **Gunicorn**, **WhiteNoise** |
| Frontend | HTML, **Tailwind** (CDN on results page), **ApexCharts**, Font Awesome |

---

## Detection pipeline

1. **`upload_video`** (`app/views.py`) accepts **MP4** only (`VideoUploadForm` / `clean_video` in `app/forms.py`).
2. Upload is saved under **`MEDIA_ROOT`**; previous **`media/`** tree is cleared for a clean run.
3. **`check_faces_in_video`** scans up to ~10 spread-out frames; if no face → JSON error `No faces detected`.
4. **`FrameCapture`** reads the video, every 20th frame runs Haar detection, saves face crops under `media/frames/`, then **`remove_non_face_and_duplicate_frames`** deduplicates.
5. **`evaluate_frames`** loads each image with Keras `image.load_img(..., target_size=(224, 224))`, applies Xception preprocessing, **`model.predict`**, aggregates **mean** of the fake probability across frames, and decides **Real vs Fake** (threshold **0.5** on that mean).
6. Results are rendered in **`templates/results.html`** with chart series passed as JSON.

The pretrained classifier is loaded once during module import:

```python
def load_model_from_hf():
    model_path = hf_hub_download(
        repo_id="abdulrehman77/deepfakedetection",
        filename="XSoftmax- 1st high P.h5",
        cache_dir=os.path.join(settings.BASE_DIR, 'models')
    )
    return tf.keras.models.load_model(model_path, compile=False)

model = load_model_from_hf()
```

---

## Model design and training reference

- **Architecture:** **Xception** (ImageNet-style input, fine-tuned for binary real/fake).
- **Training data:** Described in project documentation as aligned with the **Deepfake Detection Challenge (DFDC)** style real vs. fake video data.
- **Weights:** Hosted on Hugging Face: repo **`abdulrehman77/deepfakedetection`**, file **`XSoftmax- 1st high P.h5`**. The app downloads this file on first run into `models/` (cache).
- **Reported validation performance:** approximately **94% accuracy** on the original final-year project's held-out validation setup. The training notebook, dataset split and metric definitions are not included, so this figure is not a verified result of the portfolio adaptation.

**Training materials:** Not included in the supplied repository. A typical retraining workflow would involve:

1. Prepare face crops or frames from **real** and **fake** sources (e.g. DFDC or similar).
2. Fine-tune **Xception** with binary cross-entropy (or equivalent), match input size **224×224** and **Xception** preprocessing.
3. Export **`.h5`** and either place it locally or upload to Hugging Face and point `hf_hub_download` at your file.

---

## Repository structure

```
DeepVerify-AI/
├── app/
│   ├── views.py          # Inference pipeline, APIs (feedback, email, cancel)
│   ├── forms.py          # VideoUploadForm (MP4), email form
│   ├── models.py         # Email, Feedback
│   ├── urls.py           # Routes for upload, cancel, feedback, newsletter
│   └── admin.py          # Admin for Email & Feedback
├── deepfake_detector/
│   ├── settings.py       # DB, static/media, WhiteNoise, upload limits
│   ├── urls.py           # Root URLconf (admin + app)
│   └── wsgi.py           # Gunicorn entry
├── templates/
│   ├── landing_page.html # Main upload UI
│   ├── results.html      # Results + charts
│   ├── base.html, login.html, signup.html
├── media/                # Created at runtime (uploads, frames) — not for git
├── models/               # HF cache for downloaded .h5 — created at runtime
├── static/images/        # Original web assets and demo videos
├── requirements.txt
├── Dockerfile
├── install.sh            # pip helper (numpy first)
├── manage.py
└── README.md
```

---

## System requirements

- **Python 3.9–3.10** recommended (matches **TensorFlow 2.10.1** wheels on common platforms).
- **FFmpeg** is not invoked directly in code; OpenCV reads videos — ensure codecs your OS supports for MP4.
- **Internet** on first run to download weights from Hugging Face.

---

## Local setup and installation

### 1. Open the project folder

Download and extract the project (or clone the repository). From the parent directory, enter the folder. Adjust the name if your local folder is named differently.

```bash
cd DeepVerify-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3. Install the dependencies

Either:

```bash
chmod +x install.sh
./install.sh
```

or:

```bash
pip install --no-cache-dir numpy==1.26.4
pip install -r requirements.txt
```

### 4. Initialise the database

```bash
python manage.py migrate
```

Optional admin user:

```bash
python manage.py createsuperuser
```

### 5. Start the development server

```bash
python manage.py runserver
```

Open **http://127.0.0.1:8000/** — upload an **MP4** that contains clear **faces**.

---

## Gunicorn deployment example

After `collectstatic` (WhiteNoise serves from `STATIC_ROOT`):

```bash
python manage.py collectstatic --noinput
gunicorn deepfake_detector.wsgi:application --bind 0.0.0.0:8000
```

For platforms that inject **`PORT`** (e.g. Railway), bind to `0.0.0.0:$PORT` in your process manager or container entrypoint.

---

## Docker deployment example

Build and run (adjust port as needed):

```bash
docker build -t deepverify-ai .
docker run -p 8080:8080 -e PORT=8080 deepverify-ai
```

Note: The `Dockerfile` uses Gunicorn; ensure **`PORT`** matches your platform’s expectations. If `$PORT` is not expanded inside the container `CMD`, set the bind address in a way your host documents (shell form or explicit port).

---

## API route reference

| Method / path | Purpose |
|---------------|---------|
| `GET` `/` | Upload page (`upload_video`) |
| `POST` `/` | Submit MP4 for analysis |
| `POST`/`GET` `/cancel_processing/` | Cancel ongoing processing |
| `POST` `/api/feedback/` | JSON feedback (rating, comment, page_url) |
| `POST` `/newsletter/submit-email/` | JSON `{ "email": "..." }` |
| `/admin/` | Django admin (emails & feedback) |

---

## Configuration and limitations

- **`DEBUG`**, **`SECRET_KEY`**, and **`ALLOWED_HOSTS`** in `deepfake_detector/settings.py` are for development only. The existing hard-coded development secret must not be used for a deployed service. Before public deployment, configure a fresh secret through environment variables, set `DEBUG=False`, restrict hosts, and review upload/session and privacy controls.
- **Upload limit:** about **100 MB** per `DATA_UPLOAD_MAX_MEMORY_SIZE` / `FILE_UPLOAD_MAX_MEMORY_SIZE`.
- TensorFlow is forced to **CPU** in `app/views.py` for resource-conscious inference.
- The model is downloaded from the original referenced Hugging Face repository; weights and training data are not bundled. Availability and permission to use the weights have not been independently verified.
- Uploads and extracted faces use a shared media folder, which is cleared for a new run. The current implementation is best treated as a local, single-user demonstration rather than a production multi-user service.

---

## Credits and academic context

**Portfolio adaptation and revised documentation:** Fatima Ali — Middlesex University Dubai.

**Original project:** DeepDeception, a final-year project at Bahria University, credited in the supplied README to:

- Muhammad Salman Khan
- AbdurRehman
- Maheen Sheikh

The source implementation, application branding, model reference, media assets and original screenshot links are retained unchanged. The supplied archive does not include a standalone licence and the UI contains an all-rights-reserved notice. Confirm permission from the original rights holders, including for any model weights and media, before publishing or redistributing publicly.

## Acknowledgements

The original project documentation identifies deepfake research and the Deepfake Detection Challenge (DFDC) as influences on the model design. Xception is credited to its architecture authors through Keras Applications.
