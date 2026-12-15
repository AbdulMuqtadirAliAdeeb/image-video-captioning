# Image and Video Captioning

This is a 2026 rebuild of an older project of mine.

InceptionV3 pulls features from each image and an LSTM writes the caption. For video, it captions one frame every 2 seconds.

I trained on Flickr8k (`jxie/flickr8k` on Hugging Face), which has 5 captions per image. On 600 held-out images it scored BLEU-1 0.54 and BLEU-4 0.15.

```
pip install -r requirements.txt
python caption.py train
python caption.py predict photo.jpg
```
Training is much faster on a GPU, for example a Colab T4.
