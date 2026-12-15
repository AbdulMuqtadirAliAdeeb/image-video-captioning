# Image and Video Captioning
Rebuilt in 2026 as a reimplementation of an earlier project.

**Method:** InceptionV3 image features, LSTM decoder. Video is captioned by sampling one frame every 2 seconds.
**Data:** Flickr8k (`jxie/flickr8k` on Hugging Face), 5 captions per image.
**Results:** BLEU on a held-out split, written to `metrics.json`.

```
pip install -r requirements.txt
python caption.py train
python caption.py predict photo.jpg
```
Use a GPU (Colab T4) for training.
