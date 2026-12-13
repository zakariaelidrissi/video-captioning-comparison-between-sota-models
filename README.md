# Video Captioning: a Comparative Study between ChatGPT, Claude, and Gemini

This repository holds the dataset, code, and generated captions of our study published in *Multimedia Tools and Applications* (2026) [[paper]](https://doi.org/10.1007/s11042-026-21764-y).

We compare three multimodal models on video captioning: **GPT-4o-mini** (OpenAI), **Gemini 1.5 Flash** (Google), and **Claude 3.5 Sonnet** (Anthropic). The test set has 69 videos of increasing difficulty, each with a description written by hand.

**Main findings**
- **Claude** leads on precision metrics (BLEU and CIDEr).
- **Gemini** leads on recall and meaning metrics (ROUGE and BERTScore). It is also the cheapest and fastest.
- **GPT** gives balanced results in every category, without leading any of them.

## Method

![Workflow of the comparison](docs/workflow.png)

The same steps are applied to every video and every model:

1. **Frames.** `moviepy` extracts the frames. The code keeps one frame out of 10, then describes one out of every 3 of these, which is about one frame per second for a 30 fps video.
2. **Frame captions.** The model describes each selected frame on its own, with the prompt *"Describe the scene you see in the image."*
3. **Audio.** `ffmpeg` extracts the sound track, and the base model of Whisper transcribes it.
4. **Summary.** All frame captions and the transcript go into a single prompt. The model then writes the final description of the video.

The code uses these model versions:

| Model | Frame captions | Final summary |
|---|---|---|
| GPT | `gpt-4o-mini` | `gpt-4o-mini` |
| Gemini | `gemini-1.5-flash` | `gemini-1.5-flash` |
| Claude | `claude-3-5-sonnet-20241022` | `claude-3-5-haiku-20241022` |

The captions are compared with the hand-written descriptions using BLEU@1 to BLEU@4, METEOR, ROUGE-1, ROUGE-2, ROUGE-L, CIDEr, and BERTScore.

## Dataset

The dataset has **69 videos** in three levels of difficulty. They come from films, from YouTube, and from scenes we filmed ourselves. All of them have sound. The videos are stored at 360p in [`DatasetDivided/DownScaler`](DatasetDivided/DownScaler) (about 440 MB).

| Category | Subcategory | Prefix | Videos | Length |
|---|---|---|---|---|
| Easy | | `EC` | 11 | 30 to 60 s |
| Medium | Moderate interactions | `MI` | 3 | 60 to 95 s |
| | Multiple objects or subjects | `MOS` | 12 | |
| Difficult | Complex sound and motion | `CSM` | 19 | 90 to 240 s |
| | Context window | `CW` | 14 | |
| | High activity and distractions | `HAD` | 4 | |
| | Partially observed objects | `POO` | 2 | |
| | Scene transitions and changing backgrounds | `STCB` | 4 | |

- **Easy:** one clear subject, a still background, and little motion.
- **Medium:** light interaction between people, or several subjects in the same scene.
- **Difficult:** overlapping sounds and fast motion, stories that need to be watched to the end, many people acting at once, objects only partly visible, or quick changes of scene.

### Labels

We watched every video and wrote down what happens in it. The descriptions are in [`DatasetDivided/dataset_labels`](DatasetDivided/dataset_labels), one JSON file per category (`ec_`, `mc_`, and `dc_videos_labels.json`). They hold about 200 words per video on average. The same texts are also given in Word format.

```json
{
  "video_category": "MC",
  "sub_category": "Moderate_interactions",
  "video_name": "MI_v_1.mp4",
  "Captions": "The scene begins with Mia and Sebastian walking toward the camera ..."
}
```

The labels use the original video names (`MI_v_1.mp4`). The stored files carry a `_360p` suffix (`MI_v_1_360p.mp4`).

### Generated captions

The descriptions written by each model are in [`code/results`](code/results), with the same order and fields as the labels. The text of each description is in `summary`. With these files, you can compute every score again without calling any API.

## Results

Best model for each metric over the whole dataset. Each percentage is the relative gain of the first model over the second.

| Metric | Best model | Claude vs GPT | Gemini vs GPT | Claude vs Gemini |
|---|---|---|---|---|
| BLEU@1 | Claude | +5.9% | +2.1% | +2.4% |
| BLEU@2 | Claude | +22.9% | +5.7% | +16.2% |
| BLEU@3 | Claude | +12.0% | 0.0% | +12.0% |
| BLEU@4 | Claude | +11.8% | 0.0% | +11.8% |
| METEOR | GPT | -3.0% | -8.9% | +6.5% |
| ROUGE-1 | Gemini | +4.2% | +8.2% | -3.7% |
| ROUGE-2 | Gemini | +17.8% | +36.7% | -13.8% |
| ROUGE-L | Gemini | -5.7% | +0.4% | -6.1% |
| CIDEr | Claude | +156.6% | -50.0% | +113.2% |
| BERTScore | Gemini | -3.8% | +1.9% | -5.7% |

Claude is best on 5 metrics, Gemini on 4, and GPT on 1. Paired z-tests ($p < 0.01$) confirm most of these differences.

**Which model to use**

| Videos | Model | Reason |
|---|---|---|
| Easy | Gemini | Best ROUGE, CIDEr, and BERTScore on simple, still scenes |
| Medium | Claude | Best ROUGE, CIDEr, and BERTScore when people interact or several subjects appear |
| Difficult | Gemini | Best ROUGE and BERTScore on complex scenes. Claude is better when fine detail (CIDEr) matters most |

All three models score low on BLEU and CIDEr and above 0.5 on BERTScore. They capture the meaning of a scene well, but rarely use the same words as the human description.

## Installation

Python 3.10 is recommended. [ffmpeg](https://ffmpeg.org/) must be installed and available on the command line.

```bash
git clone https://github.com/zakariaelidrissi/video-captioning-comparison-between-sota-models.git
cd video-captioning-comparison-between-sota-models

pip install openai anthropic google-generativeai "moviepy<2.0" opencv-python openai-whisper tiktoken pillow
pip install nltk rouge-score pycocoevalcap pandas numpy matplotlib seaborn openpyxl jupyter
```

`moviepy` must be older than version 2.0, because the code imports `moviepy.editor`.

### API keys

Write your keys in [`code/_get_model_key.py`](code/_get_model_key.py):

```python
OPEN_AI_KEY: str = "your OpenAI key"
GEMINI_KEY: str = "your Google AI Studio key"
CLAUDE_KEY: str = "your Anthropic key"
```

Never commit this file once it holds your keys.

## Usage

Run the code from the `code` folder.

### Describe a video

```python
from _our_model import describe_video

summary = describe_video(
    video_path="../DatasetDivided/DownScaler/1-EasyCategory_downscale/EC_v_1_360p.mp4",
    audio=True,      # Add the Whisper transcript to the prompt
    model="gpt",     # "gpt", "claude" or "gemini"
)
print(summary)
```

The frames and the audio file are written to the working folder, then deleted at the end.

The notebooks `describe_video_with_openai.ipynb`, `describe_video-with_claude.ipynb`, and `describe_video-with_gemini.ipynb` run this function on each category. `openai_video.ipynb`, `claude_video.ipynb`, and `gemini_video.ipynb` show every step on a single video.

Some of these models may have been retired by their providers since the study. If a call fails, replace the model name in `_our_model.py` and `_get_caption.py` with a current one.

### Compute the scores

`evaluate_models.ipynb` computes BLEU, METEOR, ROUGE, and CIDEr for each category and subcategory, then draws the charts. The metric functions are in [`code/_eval.py`](code/_eval.py).

The notebook reads the labels from `./dataset_labels/`. Change this path to `../DatasetDivided/dataset_labels/` before you run it. The generated captions are read from `./results/`, which matches [`code/results`](code/results).

BERTScore and the significance tests from the paper are not part of this code yet.

## Repository structure

```
DatasetDivided/
├── DownScaler/          69 videos at 360p, sorted by category and subcategory
└── dataset_labels/      Hand-written descriptions (JSON and Word)
code/
├── _our_model.py        describe_video(): the full pipeline
├── _get_frames.py       Frame extraction (moviepy)
├── _extract_audio.py    Audio extraction (ffmpeg) and transcription (Whisper)
├── _get_caption.py      Frame captions with GPT, Gemini, and Claude
├── _get_answer.py       Final summary with each model
├── _eval.py             BLEU, METEOR, ROUGE, and CIDEr
├── _get_model_key.py    API keys
├── results/             Captions generated by each model
└── *.ipynb              Experiments and evaluation
docs/
└── workflow.png
```

## Video sources

The videos include short scenes from these films, used for research only: *The Pursuit of Happyness*, *La La Land*, *Harry Potter and the Sorcerer's Stone*, *The Lion King*, *Slumdog Millionaire*, *The Bourne Ultimatum*, *The Wolf of Wall Street*, *Interstellar*, *Memento*, *The Sixth Sense*, *Birdman*, *Inglourious Basterds*, *Mad Max: Fury Road*, *Her*, *The Social Network*, *Zodiac*, *Mission: Impossible – Fallout*, *Catch Me If You Can*, and *The Prestige*. Other videos come from YouTube or were filmed by us.

The rights to these films belong to their owners. The BSD license of this repository covers our code and labels only, not the video content.

## Citation

```bibtex
@article{elidrissi2026videocaptioning,
  author  = {El Idrissi, Zakaria and Chadi, Mohamed-Amine and Mouchawrab, Samar},
  title   = {Video captioning: a comparative study between {ChatGPT}, {Claude}, and {Gemini}},
  journal = {Multimedia Tools and Applications},
  volume  = {85},
  year    = {2026},
  doi     = {10.1007/s11042-026-21764-y}
}
```

This dataset is also used in [HiDeCap-RAG](https://github.com/zakariaelidrissi/HiDeCap-RAG), our system for finding moments in videos.

## Authors

- **Zakaria EL IDRISSI**, Mundiapolis University, Casablanca, Morocco
- **Mohamed-Amine CHADI**, Cadi Ayyad University, Marrakech, Morocco
- **Samar MOUCHAWRAB**, Mundiapolis University, Casablanca, Morocco

## License

[BSD 2-Clause](LICENSE)
