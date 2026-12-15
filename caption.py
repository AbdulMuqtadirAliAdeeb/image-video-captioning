"""Image/video captioning: InceptionV3 features + LSTM decoder, trained on Flickr8k.

python caption.py train
python caption.py predict photo.jpg   (or clip.mp4)
"""
import json, re, sys
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

MAXLEN, VOCAB = 30, 8000
cnn = tf.keras.applications.InceptionV3(include_top=False, pooling="avg")


def features(images):
    batch = np.stack([tf.image.resize(np.array(i.convert("RGB")), (299, 299)).numpy() for i in images])
    return cnn.predict(tf.keras.applications.inception_v3.preprocess_input(batch), verbose=0)


def build(vocab_size):
    img, seq = layers.Input((2048,)), layers.Input((MAXLEN,))
    state = layers.Dense(256, activation="relu")(layers.Dropout(0.4)(img))
    x = layers.Embedding(vocab_size, 256, mask_zero=True)(seq)
    x = layers.LSTM(256, return_sequences=True)(x, initial_state=[state, state])
    out = layers.Dense(vocab_size, activation="softmax")(layers.Dropout(0.4)(x))
    model = tf.keras.Model([img, seq], out)
    model.compile("adam", "sparse_categorical_crossentropy")
    return model


def greedy(model, words, feat):
    index = {w: i for i, w in enumerate(words)}
    ids = [index["startseq"]]
    while len(ids) < MAXLEN:
        x = np.zeros((1, MAXLEN), "int32")
        x[0, :len(ids)] = ids
        nxt = int(model([feat[None], x])[0, len(ids) - 1].numpy().argmax())
        if nxt == 0 or words[nxt] == "endseq":
            break
        ids.append(nxt)
    return " ".join(words[i] for i in ids[1:])


def train():
    from datasets import load_dataset
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    tf.keras.utils.set_random_seed(42)
    data = load_dataset("jxie/flickr8k", split="train").shuffle(seed=42)
    feats = np.concatenate([features(data[i:i + 64]["image"]) for i in range(0, len(data), 64)])
    text = data.remove_columns("image")
    caps = [[re.sub(r"[^a-z0-9 ]", "", text[i][f"caption_{k}"].lower()) for k in range(5)] for i in range(len(text))]
    n_test, n_val = len(caps) // 10, len(caps) // 10
    n_train = len(caps) - n_val - n_test

    vec = layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=MAXLEN + 1)
    vec.adapt([f"startseq {c} endseq" for row in caps[:n_train] for c in row])
    words = vec.get_vocabulary()

    def pairs(lo, hi):
        seqs = vec([f"startseq {c} endseq" for row in caps[lo:hi] for c in row]).numpy()
        x = np.repeat(feats[lo:hi], 5, axis=0)
        y = seqs[:, 1:]
        return (x, seqs[:, :-1]), y, (y != 0).astype("float32")

    model = build(len(words))
    xv, yv, wv = pairs(n_train, n_train + n_val)
    xt, yt, wt = pairs(0, n_train)
    model.fit(xt, yt, sample_weight=wt, validation_data=(xv, yv, wv), batch_size=128, epochs=20,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    model.save("model.keras")
    json.dump(words, open("vocab.json", "w"))

    test = range(n_train + n_val, len(caps))
    hyps = [greedy(model, words, feats[i]).split() for i in test]
    refs = [[c.split() for c in caps[i]] for i in test]
    smooth = SmoothingFunction().method1
    scores = {f"BLEU-{n}": corpus_bleu(refs, hyps, weights=[1 / n] * n, smoothing_function=smooth) for n in (1, 4)}
    print(scores)
    json.dump(scores, open("metrics.json", "w"), indent=2)


def predict(path):
    from PIL import Image
    model, words = tf.keras.models.load_model("model.keras"), json.load(open("vocab.json"))
    if path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        import cv2
        video = cv2.VideoCapture(path)
        fps, i = video.get(cv2.CAP_PROP_FPS) or 30, 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if i % int(fps * 2) == 0:  # one caption every 2 seconds
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                print(f"{i / fps:6.1f}s  {greedy(model, words, features([img])[0])}")
            i += 1
        assert i, f"could not read {path}"
    else:
        print(greedy(model, words, features([Image.open(path)])[0]))


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
    elif len(sys.argv) == 3 and sys.argv[1] == "predict":
        predict(sys.argv[2])
    else:
        sys.exit(__doc__)
