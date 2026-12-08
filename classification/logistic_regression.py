import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report

folder = 'feature_extraction/'

# ---------- Load features ----------
# Train
x_fourier = np.load(folder + 'x_fourier.npy')
x_hsv = np.load(folder + 'x_spatialhsv_train.npy')
x_dino = np.load(folder + 'x_dino_train.npy')
x_resnet = np.load(folder + 'train_resnet50.npz')['features']
y_train = np.load(folder + 'y_fourier.npy')

# Val
x_fourier_val = np.load(folder + 'x_fourier_val.npy')
x_hsv_val = np.load(folder + 'x_spatialhsv_val.npy')
x_dino_val = np.load(folder + 'x_dino_val.npy')
x_resnet_val = np.load(folder + 'val_resnet50.npz')['features']
y_val = np.load(folder + 'y_fourier_val.npy')

# Test
x_fourier_test = np.load(folder + 'x_fourier_test.npy')
x_hsv_test = np.load(folder + 'x_spatialhsv_test.npy')
x_dino_test = np.load(folder + 'x_dino_test.npy')
x_resnet_test = np.load(folder + 'test_resnet50.npz')['features']
y_test = np.load(folder + 'y_fourier_test.npy')


# ---------- Fix row order ----------
# Fourier and ResNet rows are sorted by filename while HSV and DINO are not.
crops = pd.read_csv('day_cropped/crops.csv')

def sort_rows(x, split):
    filenames = crops[crops['split'] == split]['filename'].to_numpy()
    return x[np.argsort(filenames)]

x_hsv = sort_rows(x_hsv, 'train')
x_dino = sort_rows(x_dino, 'train')
x_hsv_val = sort_rows(x_hsv_val, 'val')
x_dino_val = sort_rows(x_dino_val, 'val')
x_hsv_test = sort_rows(x_hsv_test, 'test')
x_dino_test = sort_rows(x_dino_test, 'test')

print(x_fourier.shape, x_hsv.shape, x_dino.shape, x_resnet.shape, y_train.shape)

# ---------- Combined features ----------
x_combined = np.concatenate([x_fourier, x_hsv, x_dino, x_resnet], axis=1)
x_combined_val = np.concatenate([x_fourier_val, x_hsv_val, x_dino_val, x_resnet_val], axis=1)
x_combined_test = np.concatenate([x_fourier_test, x_hsv_test, x_dino_test, x_resnet_test], axis=1)

print(x_combined.shape)

x_fourier_hsv = np.concatenate([x_fourier, x_hsv], axis=1)
x_fourier_hsv_val = np.concatenate([x_fourier_val, x_hsv_val], axis=1)
x_fourier_hsv_test = np.concatenate([x_fourier_test, x_hsv_test], axis=1)

print(x_fourier_hsv.shape)


# ---------- Train, tune, and test one feature set ----------
def run_logistic_regression(name, x_train, x_val, x_test):
    print(f"FEATURE: {name}")
    # Hyperparameter search: try different C values and keep the best
    best_C = None
    best_acc = 0
    for C in [0.0001, 0.001, 0.01, 0.1, 1, 10]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        model.fit(x_train, y_train)
        acc = accuracy_score(y_val, model.predict(x_val))
        print('C =', C, ' val accuracy =', round(acc, 3))
        if acc > best_acc:
            best_acc = acc
            best_C = C

    # Retrain with best C
    model = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, max_iter=3000))

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    test_acc = accuracy_score(y_test, y_pred)

    print('Best C =', best_C, ' test accuracy =', round(test_acc, 3))
    print(classification_report(y_test, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize='true', values_format='.2f', cmap='Blues')
    plt.title('Logistic Regression - ' + name)
    plt.savefig('classification/lr_confusion_' + name + '.png', dpi=150, bbox_inches='tight')
    plt.show()

    return [name, best_C, best_acc, test_acc]


# ---------- Run it for every feature set ----------
results = []
results.append(run_logistic_regression('Fourier', x_fourier, x_fourier_val, x_fourier_test))
results.append(run_logistic_regression('HSV', x_hsv, x_hsv_val, x_hsv_test))
results.append(run_logistic_regression('Fourier+HSV', x_fourier_hsv, x_fourier_hsv_val, x_fourier_hsv_test))
results.append(run_logistic_regression('DINO', x_dino, x_dino_val, x_dino_test))
results.append(run_logistic_regression('ResNet50', x_resnet, x_resnet_val, x_resnet_test))
results.append(run_logistic_regression('Combined', x_combined, x_combined_val, x_combined_test))

# ---------- Summary table ----------
results = pd.DataFrame(results, columns=['feature', 'best_C', 'val_acc', 'test_acc'])
print(results)
