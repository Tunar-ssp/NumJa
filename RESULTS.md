# Results

Every number here was measured, and one command repeats all of them:

```
python tools/measure.py
```

It needs a JDK (17 or newer), git, and Python with NumPy. It writes `build/results.md`.
The first run downloads Gradle, JUnit and MNIST.

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical cores
- System: Linux 6.18.44-fc-v5705
- Java: openjdk version "21.0.13.1" 2026-11-17
- Python 3.13.18, NumPy 2.5.3
- Memory: 8 GB. This is a virtual machine in the cloud, so times change a little between runs.

## Tests


- Plain Java: 2249 tests, 0 failed
- With the Vector API: 2249 tests, 0 failed

Most tests compare NumJa with answers that real NumPy 2.5.3 saved to files (`tools/make_expected.py`).

## MNIST

**Test accuracy: 98.01%** (9801 of the 10,000 test images).

- Network: Dense(784, 256), ReLU, Dropout(0.2), Dense(256, 10), in float32
- Training: Adam, learning rate 0.002 (times 0.8 after every epoch), batches of 128, 15 epochs, seed 42
- Data: 55,000 images for training, 5,000 for validation. The test images were only used for the final score.
- Training time: 63.0 s with the Vector API matmul

```
Training on 55000 images, checking on 5000
Epoch  1 | loss 0.2850 | validation accuracy 95.54% | 4.2 s
Epoch  2 | loss 0.1241 | validation accuracy 96.60% | 3.9 s
Epoch  3 | loss 0.0874 | validation accuracy 97.28% | 4.2 s
Epoch  4 | loss 0.0660 | validation accuracy 97.34% | 4.3 s
Epoch  5 | loss 0.0546 | validation accuracy 97.52% | 4.2 s
Epoch  6 | loss 0.0464 | validation accuracy 97.50% | 4.2 s
Epoch  7 | loss 0.0392 | validation accuracy 97.66% | 4.3 s
Epoch  8 | loss 0.0357 | validation accuracy 97.94% | 4.2 s
Epoch  9 | loss 0.0326 | validation accuracy 97.86% | 4.3 s
Epoch 10 | loss 0.0295 | validation accuracy 97.88% | 4.2 s
Epoch 11 | loss 0.0275 | validation accuracy 98.02% | 4.2 s
Epoch 12 | loss 0.0259 | validation accuracy 98.02% | 4.1 s
Epoch 13 | loss 0.0244 | validation accuracy 97.96% | 4.2 s
Epoch 14 | loss 0.0233 | validation accuracy 97.98% | 4.1 s
Epoch 15 | loss 0.0227 | validation accuracy 98.02% | 4.1 s
Total training time: 63.0 s
Saved the weights in Model/mnist
```

Confusion matrix (row = correct digit, column = predicted digit):

```
[[ 970    0    1    0    1    0    3    1    3    1]
 [   0 1125    4    0    0    1    2    0    3    0]
 [   2    1 1012    3    1    0    2    6    4    1]
 [   0    0    4  991    0    3    0    5    3    4]
 [   0    0    4    1  961    0    4    2    2    8]
 [   2    0    0   10    1  867    4    1    4    3]
 [   3    2    1    1    6    4  939    0    2    0]
 [   1    4    9    3    0    0    0 1004    1    6]
 [   3    0    3    3    5    5    1    3  948    3]
 [   2    3    0    4    8    3    0    4    1  984]]
```

For comparison, Phase 1 used plain SGD, float64 and no dropout. It reached 97.63% in 78.8 s, with all 60,000
training images and 8 epochs.

## Speed


Median time in milliseconds, lower is better. A dash means that the old version cannot do it.

| | Old NumJa | New NumJa | New NumJa, Vector API | NumPy |
|---|---:|---:|---:|---:|
| matmul float64 128 | 0.534 | 0.203 | 0.122 | 0.085 |
| matmul float32 128 | - | 0.136 | 0.0711 | 0.042 |
| matmul float64 512 | 29 | 8.29 | 3.5 | 5.07 |
| matmul float32 512 | - | 5.07 | 1.64 | 2.49 |
| matmul float64 1024 | 242 | 60.2 | 29.1 | 40.2 |
| matmul float32 1024 | - | 39 | 12.8 | 19.9 |
| add (1000,1000) + (1000,1000) | 2.05 | 2.29 | 2.35 | 0.836 |
| add (1000,1000) + (1000,) | - | 2.08 | 2.12 | 0.669 |
| add (1000,1000) + (1000,1) | - | 2.01 | 2.09 | 0.763 |
| sum of (1000,1000) | 0.569 | 0.374 | 0.369 | 0.278 |
| sum of (1000,1000) axis 0 | - | 0.746 | 0.663 | 0.241 |
| sum of (1000,1000) axis 1 | - | 0.384 | 0.464 | 0.281 |

What the numbers say:

- **matmul:** the plain Java version is about 4 times faster than the old one at size 1024, and the Vector API
  version about 8 times. NumPy is still faster than plain Java, and faster than both for size 128.
  On this machine the Vector API version was faster than NumPy from size 512. Other CPUs can give another order.
- **add:** not faster than the old version, and about 2.5 to 3 times slower than NumPy. The addition itself takes about
  0.85 ms, the same as NumPy. The rest is the time Java needs to allocate and clear the 8 MB result.
- **sum:** close to NumPy for the whole array, and about 3 times slower along axis 0.

## Single commands

```
./gradlew test                      all tests
./gradlew vectorTest                all tests with the Vector API matmul
./gradlew trainMnist                train and save the weights in Model/mnist
./gradlew evaluateMnist             test accuracy and confusion matrix
./gradlew exportWeights             write weights.json for the web page
python tools/make_expected.py       calculate the NumPy answers again
python tools/measure.py benchmark   only the speed table
```

On Windows, use `gradlew.bat` instead of `./gradlew`.

## Still missing compared to NumPy

- dtypes: int8, int16, unsigned, float16, complex, strings, dates, structured arrays
- Several axes at once, such as `sum(axis=(0, 1))`, and the `out=` and `where=` arguments
- Slices with `None`, a mask or index array inside a slice, and setting values with an index array
- `prod`, `cumsum`, `median`, `percentile`, `round`, `floor`, `mod`, `einsum`, `tile`, `repeat`, `pad`, `meshgrid`, `nonzero`
- `dot` when the second array has more than 2 dimensions (use `matmul`)
- linalg: `eig`, `svd`, `qr`, `cholesky`, `lstsq`, other norms, and stacks of matrices
- Changing an array in place, such as `a += b`
- `.npz` files, memory-mapped files, `fft`, masked arrays
- Arrays with more than about 2 billion elements

Different on purpose:

- `np.random` gives other numbers than NumPy for the same seed, because Java uses another algorithm.
- `exp`, `log` and similar functions of a bool array give float64, NumPy gives float16.
- `a.sum(0)` on an array without dimensions is an error. NumPy allows it for some functions.
