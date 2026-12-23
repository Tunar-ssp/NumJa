package numja.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.stream.Stream;
import numja.RandomGenerator;
import numja.ndarray;
import numja.np;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

// Checks every backward pass with the definition of a slope:
//   (loss(x + h) - loss(x - h)) / (2 * h)
class GradientTest {
    private static final double H = 1e-5;
    private static final double TOLERANCE = 1e-7;
    private final RandomGenerator random = new RandomGenerator(1);

    private interface Loss {
        double calculate();
    }

    @TestFactory
    Stream<DynamicTest> layers() {
        return Stream.of(
            check("Dense", new Dense(4, 3), true),
            check("Dense.xavier", Dense.xavier(4, 3), true),
            check("ReLU", new ReLU(), true),
            check("Sigmoid", new Sigmoid(), true),
            check("Tanh", new Tanh(), true),
            check("Softmax", new Softmax(), true),
            check("Dropout while training", new Dropout(0.4), true),
            check("Dropout after training", new Dropout(0.4), false),
            check("BatchNorm while training", new BatchNorm(4), true),
            check("BatchNorm after training", new BatchNorm(4), false),
            check("a whole network", new Sequential(new Dense(4, 6), new BatchNorm(6), new ReLU(), new Dropout(0.2),
                new Dense(6, 5), new Tanh(), Dense.xavier(5, 5), new Sigmoid(), new Dense(5, 3), new Softmax()), true));
    }

    private DynamicTest check(String name, Layer layer, boolean training) {
        return DynamicTest.dynamicTest(name, () -> checkLayer(layer, training));
    }

    private void checkLayer(Layer layer, boolean training) {
        new Sequential(layer).astype(np.float64);
        // Other start values than 1 and 0, so that a forgotten gamma or beta would be noticed.
        for (Parameter p : layer.parameters()) {
            p.value = p.value.add(random.rand(p.value.shape()));
        }
        ndarray input = random.randn(7, 4);
        ndarray output = forward(layer, input, training);

        // Any loss works. This one has a different, known gradient for every output.
        ndarray outputGradient = random.randn(output.shape());
        Loss loss = () -> forward(layer, input, training).mul(outputGradient).sum().item();

        ndarray inputGradient = layer.backward(outputGradient);
        checkGradient(loss, input, inputGradient, "input");
        for (Parameter p : layer.parameters()) {
            // The running averages of BatchNorm are not learned.
            if (p.trainable) checkGradient(loss, p.value, p.gradient, p.name);
        }
    }

    // The same seed every time, so Dropout always drops the same values.
    private static ndarray forward(Layer layer, ndarray input, boolean training) {
        np.random.seed(3);
        return layer.forward(input, training);
    }

    private static void checkGradient(Loss loss, ndarray x, ndarray gradient, String name) {
        assertArrayEquals(x.shape(), gradient.shape(), name);
        for (int i = 0; i < x.shape()[0]; i++) {
            for (int j = 0; j < x.shape()[1]; j++) {
                double original = x.get(i, j);
                x.set(i, j, original + H);
                double up = loss.calculate();
                x.set(i, j, original - H);
                double down = loss.calculate();
                x.set(i, j, original);
                assertEquals((up - down) / (2 * H), gradient.get(i, j), TOLERANCE, name + " at " + i + ", " + j);
            }
        }
    }

    @Test
    void softmaxCrossEntropy() {
        SoftmaxCrossEntropy loss = new SoftmaxCrossEntropy();
        ndarray scores = random.randn(7, 4);
        ndarray labels = random.randint(0, 4, 7);
        loss.forward(scores, labels);
        ndarray gradient = loss.backward();
        checkGradient(() -> loss.forward(scores, labels), scores, gradient, "scores");
    }
}
