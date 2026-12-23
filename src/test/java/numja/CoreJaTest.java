package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Path;
import numja.exceptions.InvalidShapeException;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class CoreJaTest {

    @Test
    void forwardReturnsProbabilitiesForEverySample() {
        CoreJa model = new CoreJa(4, 5, 3, new RandomGenerator(1));
        ndarray p = model.forward(new RandomGenerator(2).randn(6, 4));
        assertArrayEquals(new int[] {6, 3}, p.shape());
        for (int i = 0; i < 6; i++) {
            assertEquals(1.0, p.get(i, 0) + p.get(i, 1) + p.get(i, 2), 1e-12);
        }
    }

    @Test
    void lossIsCrossEntropyAveragedOverTheBatch() {
        CoreJa model = new CoreJa(2, 2, 2);
        ndarray prediction = np.array(new double[][] {{0.25, 0.75}, {0.5, 0.5}});
        ndarray target = np.array(new double[][] {{0, 1}, {1, 0}});
        double expected = -(Math.log(0.75) + Math.log(0.5)) / 2;
        assertEquals(expected, model.calculateLoss(prediction, target), 1e-12);
    }

    @Test
    void lossStaysFiniteWhenTheCorrectClassHasProbabilityZero() {
        CoreJa model = new CoreJa(2, 2, 2);
        double loss = model.calculateLoss(np.array(new double[][] {{1, 0}}), np.array(new double[][] {{0, 1}}));
        assertEquals(-Math.log(1e-12), loss, 1e-9);
    }

    @Test
    void weightsStartWithHeAndXavierSizes() {
        CoreJa model = new CoreJa(784, 256, 10, new RandomGenerator(3));
        checkMeanAndStd(model.W1, Math.sqrt(2.0 / 784));
        checkMeanAndStd(model.W2, Math.sqrt(2.0 / (256 + 10)));
        assertTrue(model.W1.min().item() < 0, "some weights must be negative");
    }

    private static void checkMeanAndStd(ndarray w, double expectedStd) {
        double mean = w.mean().item();
        double std = Math.sqrt(np.power(w.subtract(mean), 2).mean().item());
        assertEquals(0.0, mean, expectedStd * 0.1);
        assertEquals(expectedStd, std, expectedStd * 0.1);
    }

    // Compares backward() with the slope measured by moving each weight a tiny bit.
    @Test
    void gradientsAreCorrectForABatch() {
        CoreJa model = new CoreJa(4, 6, 3, new RandomGenerator(5));
        ndarray input = new RandomGenerator(6).randn(7, 4);
        ndarray target = np.zeros(7, 3);
        for (int i = 0; i < 7; i++) {
            target.set(i, i % 3, 1);
        }

        model.backward(model.forward(input).subtract(target));

        checkGradient(model, input, target, model.b1, model.db1);
        checkGradient(model, input, target, model.b2, model.db2);
        checkGradient(model, input, target, model.W1, model.dW1);
        checkGradient(model, input, target, model.W2, model.dW2);
    }

    private static void checkGradient(CoreJa model, ndarray input, ndarray target, ndarray weights, ndarray gradient) {
        assertArrayEquals(weights.shape(), gradient.shape());
        double h = 1e-5;
        for (int i = 0; i < weights.shape()[0]; i++) {
            for (int j = 0; j < weights.shape()[1]; j++) {
                double original = weights.get(i, j);
                weights.set(i, j, original + h);
                double lossUp = model.calculateLoss(model.forward(input), target);
                weights.set(i, j, original - h);
                double lossDown = model.calculateLoss(model.forward(input), target);
                weights.set(i, j, original);

                assertEquals((lossUp - lossDown) / (2 * h), gradient.get(i, j), 1e-7);
            }
        }
    }

    @Test
    void biasKeepsItsShapeAfterABatchStep() {
        CoreJa model = new CoreJa(4, 3, 2, new RandomGenerator(1));
        model.backward(model.forward(np.ones(5, 4)).subtract(np.zeros(5, 2)));
        model.step(0.1);
        assertArrayEquals(new int[] {1, 3}, model.b1.shape());
        assertArrayEquals(new int[] {1, 2}, model.b2.shape());
    }

    @Test
    void learnsXor() {
        ndarray input = np.array(new double[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        ndarray target = np.array(new double[][] {{1, 0}, {0, 1}, {0, 1}, {1, 0}});
        CoreJa model = new CoreJa(2, 16, 2, new RandomGenerator(4));
        for (int i = 0; i < 2000; i++) {
            model.backward(model.forward(input).subtract(target));
            model.step(0.5);
        }
        assertTrue(model.calculateLoss(model.forward(input), target) < 0.05);
    }

    @Test
    void saveAndLoadKeepTheWeights(@TempDir Path folder) throws IOException {
        String name = folder.resolve("model").toString();
        CoreJa saved = new CoreJa(4, 3, 2, new RandomGenerator(1));
        saved.save(name);
        CoreJa loaded = new CoreJa(4, 3, 2, new RandomGenerator(2));
        loaded.load(name);
        assertEquals(saved.W1.get(3, 2), loaded.W1.get(3, 2));
        assertEquals(saved.b2.get(0, 1), loaded.b2.get(0, 1));
    }

    @Test
    void loadRejectsWeightsOfAnotherSize(@TempDir Path folder) throws IOException {
        String name = folder.resolve("model").toString();
        new CoreJa(4, 6, 2).save(name);
        assertThrows(InvalidShapeException.class, () -> new CoreJa(4, 3, 2).load(name));
    }
}
