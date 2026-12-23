package numja.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import numja.Expected;
import numja.ndarray;
import numja.np;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;

class LayerTest {
    @BeforeEach
    void seed() {
        np.random.seed(1);
    }

    @Test
    void denseStartsWithHeOrXavierSizes() {
        ndarray he = new Dense(784, 256).parameters().get(0).value;
        assertEquals(0, he.mean().item(), 0.001);
        assertEquals(Math.sqrt(2.0 / 784), he.std().item(), 0.001);
        ndarray xavier = Dense.xavier(784, 256).parameters().get(0).value;
        assertEquals(Math.sqrt(2.0 / (784 + 256)), xavier.std().item(), 0.001);
    }

    @Test
    void networksCalculateInFloat32() {
        Sequential network = new Sequential(new Dense(4, 3), new BatchNorm(3), new ReLU(), new Dropout(0.5), new Sigmoid(), new Tanh(), new Softmax());
        ndarray output = network.forward(np.random.randn(5, 4).astype(np.float32), true);
        assertEquals(np.float32, output.dtype());
        assertEquals(np.float32, network.backward(output).dtype());
        for (Parameter p : network.parameters()) assertEquals(np.float32, p.value.dtype(), p.name);
    }

    @Test
    void dropoutKeepsTheAverageAndDoesNothingAfterTraining() {
        ndarray ones = np.ones(100, 1000);
        Dropout dropout = new Dropout(0.2);
        ndarray output = dropout.forward(ones, true);
        assertEquals(0.2, output.eq(0).mean().item(), 0.01);
        assertEquals(1.0, output.mean().item(), 0.01);
        assertSame(ones, dropout.forward(ones, false));
        assertThrows(IllegalArgumentException.class, () -> new Dropout(1));
    }

    @Test
    void batchNormNormalizesAndLearnsTheAverages() {
        BatchNorm layer = new BatchNorm(3);
        ndarray input = np.random.randn(200, 3).mul(5).add(10);
        ndarray output = layer.forward(input, true);
        assertEquals(0, np.abs(output.mean(0)).max().item(), 1e-6);
        assertEquals(1, output.std(0).max().item(), 1e-4);
        for (int i = 0; i < 200; i++) layer.forward(input, true);
        // After many batches, a single sample is normalized in the same way.
        ndarray single = layer.forward(input.get("0:1"), false);
        assertEquals(output.get(0, 0), single.get(0, 0), 1e-4);
    }

    @Test
    void lossStaysFiniteForVeryWrongScores() {
        SoftmaxCrossEntropy loss = new SoftmaxCrossEntropy();
        double value = loss.forward(np.array(new double[][] {{1000, 0}}), np.array(new int[] {1}));
        assertEquals(-Math.log(1e-12), value, 1e-9);
        assertEquals(-1.0, loss.backward().get(0, 1)); // still a full step in the right direction
    }

    @Test
    void lossIsTheAverageOverTheBatch() {
        // softmax of log(p) is p again
        ndarray scores = np.log(np.array(new double[][] {{0.25, 0.75}, {0.5, 0.5}}));
        double value = new SoftmaxCrossEntropy().forward(scores, np.array(1, 0));
        assertEquals(-(Math.log(0.75) + Math.log(0.5)) / 2, value, 1e-9);
    }

    @TestFactory
    Stream<DynamicTest> optimizersFollowTheirFormulas() {
        return Expected.tests("optimizers.tsv", Map.of(
            "sgd", (a, o) -> fiveSteps(a[0], new SGD(0.01)),
            "momentum", (a, o) -> fiveSteps(a[0], new SGD(0.01, 0.9)),
            "adam", (a, o) -> fiveSteps(a[0], new Adam(0.01))));
    }

    private static ndarray fiveSteps(ndarray start, Optimizer optimizer) {
        Parameter p = new Parameter("w", start, true);
        for (int i = 0; i < 5; i++) {
            p.gradient = p.value.mul(2).mul(np.array(1.0, 10.0, 0.1));
            optimizer.step(List.of(p));
        }
        return p.value;
    }

    @Test
    void splitKeepsEverySampleOnce() {
        Dataset data = new Dataset(np.arange(20).reshape(10, 2), np.arange(10));
        Dataset[] parts = data.split(3, np.random);
        assertEquals(7, parts[0].size());
        assertEquals(3, parts[1].size());
        assertTrue(np.arrayEqual(np.arange(10), np.sort(np.concatenate(parts[0].y, parts[1].y))));
        // Every row still belongs to its label.
        assertTrue(np.arrayEqual(parts[0].y.mul(2), parts[0].x.get(":, 0")));
    }
}
