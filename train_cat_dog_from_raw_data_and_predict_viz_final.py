from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# =========================
# 설정
# =========================
BASE_DIR = Path(__file__).resolve().parent

# 데이터 폴더 자동 판별
# 1) 현재 폴더가 raw_data인 경우: BASE_DIR/cat 또는 BASE_DIR/dog가 존재
# 2) 아니면 BASE_DIR/raw_data를 데이터 루트로 사용
if (BASE_DIR / "cat").exists() or (BASE_DIR / "dog").exists():
    DATA_DIR = BASE_DIR
else:
    DATA_DIR = BASE_DIR / "raw_data"

MODEL_PATH = (BASE_DIR.parent / "cat_dog_best.keras") if BASE_DIR.name == "raw_data" else (BASE_DIR / "cat_dog_best.keras")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 11
EPOCHS = 8

NEW_IMAGE_PATH = r"C:\workspace_bigdata\Lee\ML\dc\new_cat.jpg"

CAT_FOLDERS = ["cat", "cat1", "cat2"]
DOG_FOLDERS = ["dog", "dog2", "dog3"]

N_SAMPLE_PRED = 12

# 오답(또는 불확실) 이미지들을 개별 팝업으로 띄울지 여부
SHOW_MISCLASSIFIED_POPUPS = True
MAX_MISCLASSIFIED_POPUPS = 8

# 확률이 0.5 근처(애매한 예측) 팝업도 띄울지 여부
SHOW_UNCERTAIN_POPUPS = False
UNCERTAIN_BAND = 0.08
MAX_UNCERTAIN_POPUPS = 8


# =========================
# 유틸
# =========================
def is_image(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]


def load_image_for_ds(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, tf.cast(label, tf.float32)


def collect_files(data_dir: Path):
    if not data_dir.exists():
        raise FileNotFoundError(f"데이터 폴더가 없습니다: {data_dir}")

    cat_files = []
    for fd in CAT_FOLDERS:
        d = data_dir / fd
        if d.exists():
            cat_files += [p for p in d.glob("*.*") if is_image(p)]

    dog_files = []
    for fd in DOG_FOLDERS:
        d = data_dir / fd
        if d.exists():
            dog_files += [p for p in d.glob("*.*") if is_image(p)]

    if len(cat_files) == 0 or len(dog_files) == 0:
        raise RuntimeError(
            f"이미지 수가 부족합니다.\n"
            f"cat_files={len(cat_files)}, dog_files={len(dog_files)}\n"
            f"DATA_DIR={data_dir}"
        )

    file_paths = [str(p) for p in (cat_files + dog_files)]
    labels = [0] * len(cat_files) + [1] * len(dog_files)

    class_names = ["cat", "dog"]
    print("[INFO] file counts:", {"cat": len(cat_files), "dog": len(dog_files), "total": len(file_paths)})
    return file_paths, labels, class_names


def split_indices(n: int, train_ratio=0.8, val_ratio=0.1):
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise RuntimeError("데이터가 너무 적어 test 분할이 0 이하입니다. 이미지 수를 늘리십시오.")
    return n_train, n_val, n_test


def build_datasets_grouped(data_dir: Path):
    file_paths, labels, class_names = collect_files(data_dir)

    n = len(file_paths)
    n_train, n_val, n_test = split_indices(n, train_ratio=0.8, val_ratio=0.1)

    rng = np.random.default_rng(SEED)
    idx = np.arange(n)
    rng.shuffle(idx)

    file_paths = np.array(file_paths)[idx]
    labels = np.array(labels, dtype=np.float32)[idx]

    train_paths, train_labels = file_paths[:n_train], labels[:n_train]
    val_paths, val_labels = file_paths[n_train:n_train + n_val], labels[n_train:n_train + n_val]
    test_paths, test_labels = file_paths[n_train + n_val:], labels[n_train + n_val:]

    def make_ds(paths, labs, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((paths, labs))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(load_image_for_ds, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = make_ds(train_paths, train_labels, shuffle=True)
    val_ds = make_ds(val_paths, val_labels, shuffle=False)
    test_ds = make_ds(test_paths, test_labels, shuffle=False)

    print("[INFO] split sizes:", {"train": len(train_paths), "val": len(val_paths), "test": len(test_paths)})
    return train_ds, val_ds, test_ds, class_names, (test_paths, test_labels)


# =========================
# 모델
# =========================
def build_model():
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


# =========================
# 시각화: 학습 곡선
# =========================
def plot_training_history(history):
    h = history.history
    epochs = np.arange(1, len(h.get("loss", [])) + 1)

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, h.get("accuracy", []), label="train_acc")
    plt.plot(epochs, h.get("val_accuracy", []), label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training History: Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(epochs, h.get("loss", []), label="train_loss")
    plt.plot(epochs, h.get("val_loss", []), label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training History: Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()

    if "auc" in h and "val_auc" in h:
        plt.figure(figsize=(10, 4))
        plt.plot(epochs, h.get("auc", []), label="train_auc")
        plt.plot(epochs, h.get("val_auc", []), label="val_auc")
        plt.xlabel("Epoch")
        plt.ylabel("AUC")
        plt.title("Training History: AUC")
        plt.legend()
        plt.tight_layout()
        plt.show()


# =========================
# 평가용 예측 수집
# =========================
def evaluate_and_collect_predictions(model, test_ds):
    y_true = []
    y_prob = []
    for x_batch, y_batch in test_ds:
        p = model.predict(x_batch, verbose=0).ravel()
        y_prob.extend(p.tolist())
        y_true.extend(y_batch.numpy().ravel().tolist())
    y_true = np.array(y_true, dtype=np.int32)
    y_prob = np.array(y_prob, dtype=np.float32)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    return y_true, y_prob, y_pred

'''
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=2).numpy()

    plt.figure(figsize=(5, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], class_names)
    plt.yticks([0, 1], class_names)

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.show()

    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    print("\n[CONFUSION MATRIX COUNTS]")
    print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)
'''
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=2).numpy()

    plt.figure(figsize=(5, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks([0, 1], class_names)
    plt.yticks([0, 1], class_names)

    # 진한 배경(큰 값)에는 흰 글자, 연한 배경(작은 값)에는 검은 글자
    threshold = cm.max() / 2.0 if cm.max() > 0 else 0

    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            text_color = "black" if val > threshold else "white"
            plt.text(j, i, str(val), ha="center", va="center", color=text_color)

    plt.tight_layout()
    plt.show()

    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    print("\n[CONFUSION MATRIX COUNTS]")
    print("TN:", tn, "FP:", fp, "FN:", fn, "TP:", tp)

def plot_roc_curve(y_true, y_prob):
    thresholds = np.unique(y_prob)[::-1]
    tprs = []
    fprs = []

    P = max(1, int((y_true == 1).sum()))
    N = max(1, int((y_true == 0).sum()))

    for t in thresholds:
        y_hat = (y_prob >= t).astype(np.int32)
        tp = int(((y_true == 1) & (y_hat == 1)).sum())
        fp = int(((y_true == 0) & (y_hat == 1)).sum())
        tprs.append(tp / P)
        fprs.append(fp / N)

    order = np.argsort(fprs)
    fprs_s = np.array(fprs)[order]
    tprs_s = np.array(tprs)[order]

    # NumPy 최신 버전 대응: trapz 대신 trapezoid
    auc_approx = np.trapezoid(tprs_s, fprs_s)

    plt.figure(figsize=(6, 6))
    plt.plot(fprs_s, tprs_s, label=f"ROC (AUC≈{auc_approx:.4f})")
    plt.plot([0, 1], [0, 1], label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n[ROC]")
    print(f"AUC(approx)={auc_approx:.4f}")


# =========================
# 요청하신 "사진 평가 팝업" (원본, 입력, 확률/판정)
# =========================
def show_prediction_popup(img_path: str, img_orig, img_resized, prob_cat: float, prob_dog: float, pred_label: str, conf: float):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(img_orig)
    plt.axis("off")
    plt.title("Original")

    plt.subplot(1, 2, 2)
    plt.imshow(img_resized)
    plt.axis("off")
    plt.title("Model Input (224x224)")

    plt.suptitle(
        f"Prediction: {pred_label} (confidence={conf:.4f}) | "
        f"prob_cat={prob_cat:.4f}, prob_dog={prob_dog:.4f}"
    )

    plt.tight_layout()
    plt.show()


def predict_one_popup(model, img_path: str, class_names):
    p = Path(img_path)
    if not p.exists():
        raise FileNotFoundError(f"이미지 파일이 없습니다: {img_path}")

    img_orig = tf.keras.utils.load_img(str(p))
    img_resized = tf.keras.utils.load_img(str(p), target_size=IMG_SIZE)

    x = tf.keras.utils.img_to_array(img_resized)
    x = np.expand_dims(x, axis=0).astype(np.float32) / 255.0

    prob_dog = float(model.predict(x, verbose=0).ravel()[0])
    prob_cat = 1.0 - prob_dog

    pred_label = class_names[1] if prob_dog >= 0.5 else class_names[0]
    conf = prob_dog if pred_label == class_names[1] else prob_cat

    show_prediction_popup(str(p), img_orig, img_resized, prob_cat, prob_dog, pred_label, conf)

    print("\n[NEW IMAGE RESULT]")
    print("file:", img_path)
    print(f"prob_{class_names[0]}={prob_cat:.4f}, prob_{class_names[1]}={prob_dog:.4f}")
    print(f"pred={pred_label}, confidence={conf:.4f}")


# =========================
# 테스트 샘플 그리드
# =========================
def plot_sample_predictions(model, test_paths, test_labels, class_names, n_samples=12):
    n = len(test_paths)
    if n == 0:
        return
    n_samples = min(n_samples, n)

    rng = np.random.default_rng(SEED)
    pick = rng.choice(np.arange(n), size=n_samples, replace=False)

    cols = 4
    rows = int(np.ceil(n_samples / cols))

    plt.figure(figsize=(14, 3.5 * rows))
    for k, i in enumerate(pick, start=1):
        path = str(test_paths[i])
        true_y = int(test_labels[i])

        img = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
        x = tf.keras.utils.img_to_array(img)
        x = np.expand_dims(x, axis=0).astype(np.float32) / 255.0

        prob1 = float(model.predict(x, verbose=0).ravel()[0])  # class 1 = dog
        pred_y = 1 if prob1 >= 0.5 else 0

        true_name = class_names[true_y]
        pred_name = class_names[pred_y]
        conf = prob1 if pred_y == 1 else (1.0 - prob1)

        plt.subplot(rows, cols, k)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"T:{true_name}  P:{pred_name}  conf:{conf:.2f}")

    plt.suptitle("Test Samples: True vs Pred", y=1.02)
    plt.tight_layout()
    plt.show()


# =========================
# 선택: 오답/애매 예측 이미지 개별 "평가 팝업" 띄우기
# =========================
def popup_misclassified_and_uncertain(model, test_paths, test_labels, class_names):
    mis_idx = []
    unc_idx = []

    for i in range(len(test_paths)):
        path = str(test_paths[i])
        true_y = int(test_labels[i])

        img_resized = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
        x = tf.keras.utils.img_to_array(img_resized)
        x = np.expand_dims(x, axis=0).astype(np.float32) / 255.0

        prob_dog = float(model.predict(x, verbose=0).ravel()[0])
        pred_y = 1 if prob_dog >= 0.5 else 0

        if pred_y != true_y:
            mis_idx.append((i, prob_dog))

        if abs(prob_dog - 0.5) <= UNCERTAIN_BAND:
            unc_idx.append((i, abs(prob_dog - 0.5)))

    if SHOW_MISCLASSIFIED_POPUPS and len(mis_idx) > 0:
        # 오답 중에서 확신(confidence)이 큰 순서로 상위 N개
        # dog로 예측이면 conf=prob_dog, cat로 예측이면 conf=1-prob_dog
        scored = []
        for i, prob_dog in mis_idx:
            pred_y = 1 if prob_dog >= 0.5 else 0
            conf = prob_dog if pred_y == 1 else (1.0 - prob_dog)
            scored.append((i, conf, prob_dog))
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:MAX_MISCLASSIFIED_POPUPS]

        for i, conf, prob_dog in scored:
            path = str(test_paths[i])
            img_orig = tf.keras.utils.load_img(path)
            img_resized = tf.keras.utils.load_img(path, target_size=IMG_SIZE)

            prob_cat = 1.0 - prob_dog
            pred_label = class_names[1] if prob_dog >= 0.5 else class_names[0]
            show_prediction_popup(path, img_orig, img_resized, prob_cat, prob_dog, pred_label, conf)

    if SHOW_UNCERTAIN_POPUPS and len(unc_idx) > 0:
        # 0.5에 가장 가까운 순서로 상위 N개
        unc_idx.sort(key=lambda x: x[1])
        unc_idx = unc_idx[:MAX_UNCERTAIN_POPUPS]

        for i, _ in unc_idx:
            path = str(test_paths[i])
            img_orig = tf.keras.utils.load_img(path)
            img_resized = tf.keras.utils.load_img(path, target_size=IMG_SIZE)

            x = tf.keras.utils.img_to_array(img_resized)
            x = np.expand_dims(x, axis=0).astype(np.float32) / 255.0
            prob_dog = float(model.predict(x, verbose=0).ravel()[0])
            prob_cat = 1.0 - prob_dog
            pred_label = class_names[1] if prob_dog >= 0.5 else class_names[0]
            conf = prob_dog if pred_label == class_names[1] else prob_cat

            show_prediction_popup(path, img_orig, img_resized, prob_cat, prob_dog, pred_label, conf)


# =========================
# 메인
# =========================
def main():
    print("[INFO] BASE_DIR:", BASE_DIR)
    print("[INFO] DATA_DIR:", DATA_DIR)
    print("[INFO] MODEL_PATH:", MODEL_PATH)

    train_ds, val_ds, test_ds, class_names, (test_paths, test_labels) = build_datasets_grouped(DATA_DIR)

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_history(history)

    print("\n[TEST EVALUATION]")
    test_loss, test_acc, test_auc = model.evaluate(test_ds, verbose=1)
    print(f"test_loss={test_loss:.4f}, test_accuracy={test_acc:.4f}, test_auc={test_auc:.4f}")

    if MODEL_PATH.exists():
        best_model = tf.keras.models.load_model(MODEL_PATH)
        print("[INFO] loaded best model:", MODEL_PATH)
    else:
        best_model = model
        print("[INFO] best model file not found, using current model")

    y_true, y_prob, y_pred = evaluate_and_collect_predictions(best_model, test_ds)
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_roc_curve(y_true, y_prob)

    plot_sample_predictions(best_model, test_paths, test_labels, class_names, n_samples=N_SAMPLE_PRED)

    # 선택: 오답/애매 예측 이미지를 개별 평가 팝업으로 띄우기
    popup_misclassified_and_uncertain(best_model, test_paths, test_labels, class_names)

    print("\n[CHECK] image exists:", Path(NEW_IMAGE_PATH).exists(), NEW_IMAGE_PATH)
    if Path(NEW_IMAGE_PATH).exists():
        predict_one_popup(best_model, NEW_IMAGE_PATH, class_names)
    else:
        print("[WARN] NEW_IMAGE_PATH가 존재하지 않아 예측을 건너뜁니다.")


if __name__ == "__main__":
    main()