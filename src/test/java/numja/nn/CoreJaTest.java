package numja.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.function.Supplier;
import java.util.stream.Stream;
import numja.exceptions.InvalidShapeException;
import numja.ndarray;
import numja.np;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.api.io.TempDir;

class CoreJaTest {
    @BeforeEach
    void seed() {
        np.random.seed(1);
    }

    private static final Dataset XOR = new Dataset(
        np.array(new float[][] {{0, 0}, {0, 1}, {1, 0}, {1, 1}}), np.array(0, 1, 1, 0));

    @TestFactory
    Stream<DynamicTest> learnsXorWithEveryOptimizer() {
        return Stream.of(learns("SGD", () -> new SGD(0.5)), learns("momentum", () -> new SGD(0.1, 0.9)),
            learns("Adam", () -> new Adam(0.01)));
    }

    private static DynamicTest learns(String name, Supplier<Optimizer> optimizer) {
        return DynamicTest.dynamicTest(name, () -> {
            np.random.seed(1);
            CoreJa model = new CoreJa(2, 16, 2);
            Optimizer o = optimizer.get();
            double loss = 0;
            for (int i = 0; i < 1000; i++) loss = model.trainEpoch(XOR, 4, o);
            assertTrue(loss < 0.05, "loss " + loss);
            assertEquals(1.0, model.accuracy(XOR));
        });
    }

    @Test
    void theSameSeedGivesTheSameWeights() {
        ndarray[] results = new ndarray[2];
        for (int run = 0; run < 2; run++) {
            np.random.seed(9);
            CoreJa model = new CoreJa(new Sequential(new Dense(2, 8), new BatchNorm(8), new ReLU(), new Dropout(0.3), new Dense(8, 2)));
            Optimizer optimizer = new Adam(0.01);
            for (int i = 0; i < 20; i++) model.trainEpoch(XOR, 3, optimizer);
            results[run] = model.network.parameters().get(0).value;
        }
        assertTrue(np.arrayEqual(results[0], results[1]));
    }

    @Test
    void probabilitiesSumToOne() {
        ndarray p = new CoreJa(4, 5, 3).probabilities(np.random.randn(6, 4));
        assertTrue(np.allclose(p.sum(1), np.ones(6)));
    }

    @Test
    void confusionMatrixCountsRowsAsCorrectLabels() {
        ndarray m = CoreJa.confusionMatrix(np.array(0, 0, 1, 2), np.array(0, 1, 1, 0), 3);
        assertTrue(np.arrayEqual(np.array(new int[][] {{1, 1, 0}, {0, 1, 0}, {1, 0, 0}}), m));
    }

    @Test
    void saveAndLoadGiveTheSameNetwork(@TempDir Path folder) throws IOException {
        CoreJa saved = withBatchNorm();
        saved.trainEpoch(XOR, 4, new SGD(0.1)); // changes the running averages too
        saved.save(folder);
        CoreJa loaded = withBatchNorm();
        loaded.load(folder);
        assertTrue(np.arrayEqual(saved.probabilities(XOR.x), loaded.probabilities(XOR.x)));
    }

    private static CoreJa withBatchNorm() {
        return new CoreJa(new Sequential(new Dense(2, 4), new BatchNorm(4), new ReLU(), new Dense(4, 2)));
    }

    @Test
    void loadRejectsWeightsOfAnotherSizeAndChangesNothing(@TempDir Path folder) throws IOException {
        new CoreJa(4, 3, 5).save(folder);
        CoreJa model = new CoreJa(4, 3, 2); // W1 and b1 fit, W2 does not
        ndarray before = model.network.parameters().get(0).value;
        assertThrows(InvalidShapeException.class, () -> model.load(folder));
        assertTrue(np.arrayEqual(before, model.network.parameters().get(0).value));
    }

    @Test
    void exportsJson(@TempDir Path folder) throws IOException {
        CoreJa model = new CoreJa(1, 1, 1);
        int i = 0;
        for (Parameter p : model.network.parameters()) p.value = np.full(new int[] {1, 1}, 0.1 + i++, np.float32);
        model.exportToJSON(folder.resolve("w.json"));
        assertEquals("{\"W1\":[[0.1]],\"b1\":[[1.1]],\"W2\":[[2.1]],\"b2\":[[3.1]]}", Files.readString(folder.resolve("w.json")));
    }
}
