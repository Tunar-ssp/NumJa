<img src="docs/images/banner.png" alt="NumJa, with three MNIST digits printed as arrays of numbers">

I made the first version of NumJa for my OOP class, to learn Java better. Then I rebuilt it to work much more like the real NumPy. Now it has N-dimensional arrays, broadcasting, slicing with views, linear algebra and `.npy` files. On top of it there is a small neural network library, CoreJa, that reads handwritten digits with **99.09%** accuracy.

It uses only the Java standard library. JUnit is there just for the tests.

<img src="docs/images/demo.gif" alt="Drawing digits on the demo page while the network predicts them">

**[Try it here](https://tunar-ssp.github.io/NumJaMl/)** and draw a digit yourself. The network is trained in Java, saved as `.npy`, and the browser loads the same files. You see the drawing, the 28x28 input, the 512 hidden neurons and the answer.

## Same thing in NumPy and NumJa

Java has no operator overloading and no `a[1:3]`, so operations are methods and slices are strings.

<table>
<tr><th>NumPy</th><th>NumJa</th></tr>
<tr><td>

```python
a = np.arange(12).reshape(3, 4)

a[::2, 1:]
a[:, ::-1]
a[a > 5]

a - a.mean(axis=0)
a.sum(axis=1, keepdims=True)
np.where(a > 5, a, 0)

x = np.linalg.solve(m, b)
np.save("x.npy", x)
```

</td><td>

```java
ndarray a = np.arange(12).reshape(3, 4);

a.get("::2, 1:");
a.get(":, ::-1");
a.get(a.gt(5));

a.sub(a.mean(0));
a.sum(1, true);
np.where(a.gt(5), a, 0);

ndarray x = np.linalg.solve(m, b);
np.save("x.npy", x);
```

</td></tr>
</table>

It prints like NumPy too:

```
System.out.println(a.sub(a.mean(0)));

[[-4. -4. -4. -4.]
 [ 0.  0.  0.  0.]
 [ 4.  4.  4.  4.]]
```

## How slicing works without copying

My first version was a `double[][]`, so every transpose and slice copied everything. Now all numbers are in one flat array, and an ndarray only remembers its shape, its strides (how far to jump for the next element on each axis) and where it starts.

<img src="docs/images/views.png" alt="One flat array seen as four different arrays, with the shape and strides of each">

These four arrays are the same memory. Change one and the others change too. Broadcasting uses the same trick: a stride of 0 reads the same value again and again.

## The neural network

```java
CoreJa model = new CoreJa(new Sequential(
    new Dense(784, 512),
    new ReLU(),
    new Dropout(0.1),
    Dense.xavier(512, 10)));

model.trainEpoch(training, 128, new Adam(0.002));
```

There is also Sigmoid, Tanh, Softmax, BatchNorm and SGD with momentum. Each layer has its own `backward`, and the tests compare it with a numerical gradient.

<img src="docs/images/training.gif" alt="Weights of 40 neurons turning from noise into strokes during training, next to the validation accuracy">

Each square is the weights of one neuron. They start as random noise and turn into detectors for small strokes. A few stay noise.

Every epoch the digits are bent, rotated and stretched a little ([Distort.java](examples/mnist/Distort.java)), so the network can also read handwriting that is different from MNIST.

Training takes about 7 minutes on 2 CPU cores. The network has never seen the 10,000 test images, and it gets 9,909 of them right. Here are all 91 mistakes, with the correct digit in gray and the network's answer in orange:

<img src="docs/images/mistakes.png" alt="All 91 test digits that the network got wrong">

## Speed

<img src="docs/images/speed.png" alt="Matrix multiplication of size 1024: old NumJa 358 ms, plain Java 89.1 ms, Vector API 42.7 ms, NumPy 18.9 ms">

Matrix multiplication is about 8 times faster than in my first version, and still a bit more than 2 times slower than NumPy. What helped: cutting the matrix into blocks that fit in the CPU cache, and SIMD instructions with Java's Vector API. The Vector API is still experimental in Java, so NumJa also works without it.

Adding two arrays did not get faster. NumPy is about 3 times faster there, because Java spends most of that time creating the result array.

Measured on a 2-core Intel Xeon at 2.10 GHz, Java 21, NumPy 2.5.3, both using 2 cores.

## Tests

<img src="docs/images/tests.png" alt="2,249 tests as small squares, grouped by what they check">

One square is one test. Most of them were first calculated by real NumPy, and NumJa has to give the same answer. If NumPy raises an error, NumJa has to raise one too.

## Run it

You need Java 17 or newer.

```
git clone https://github.com/Tunar-ssp/NumJaMl
cd NumJaMl
./gradlew test             # all tests
./gradlew trainMnist       # downloads MNIST and trains
./gradlew evaluateMnist    # accuracy and confusion matrix
```

On Windows use `gradlew.bat`. For the demo page run `python -m http.server -d docs` and open http://localhost:8000.

`python tools/measure.py` repeats the tests, the training and the speed comparison on your computer. It needs NumPy.

## Problems

- No `a += b`. Every operation creates a new array.
- `sum` and the others take only one axis, not `(0, 1)`.
- No complex numbers, `einsum`, `svd` or `eig`.
- The network has only Dense layers, no convolutions. Unusual handwriting can still fool it, for example a 9 with a long flat tail.
