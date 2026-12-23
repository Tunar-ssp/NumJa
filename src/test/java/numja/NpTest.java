package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import numja.exceptions.InvalidShapeException;
import numja.exceptions.InvalidSliceException;
import numja.exceptions.OutOfBoundsException;
import org.junit.jupiter.api.Test;

class NpTest {
    private static final double TOLERANCE = 1e-12;

    // ---- softmax ----

    @Test
    void softmaxDoesNotOverflowOnLargeValues() {
        ndarray p = np.softmax(np.array(new double[][] {{1000, 1001}}));
        // Only the difference between the values matters: 1 / (1 + e) and e / (1 + e).
        assertEquals(1 / (1 + Math.E), p.get(0, 0), TOLERANCE);
        assertEquals(Math.E / (1 + Math.E), p.get(0, 1), TOLERANCE);
    }

    @Test
    void softmaxDoesNotUnderflowOnVeryNegativeValues() {
        ndarray p = np.softmax(np.array(new double[][] {{-1000, -1000}}));
        assertEquals(0.5, p.get(0, 0), TOLERANCE);
    }

    @Test
    void softmaxWorksOnEachRowByDefault() {
        ndarray p = np.softmax(np.array(new double[][] {{1, 2, 3}, {5, 5, 5}}));
        assertEquals(1.0, p.get(0, 0) + p.get(0, 1) + p.get(0, 2), TOLERANCE);
        assertEquals(1.0 / 3, p.get(1, 0), TOLERANCE);
    }

    @Test
    void softmaxAxis0MakesEachColumnSumToOne() {
        ndarray p = np.softmax(np.array(new double[][] {{0, 7}, {Math.log(3), 7}}), 0);
        assertEquals(0.25, p.get(0, 0), TOLERANCE);
        assertEquals(0.75, p.get(1, 0), TOLERANCE);
        assertEquals(0.5, p.get(0, 1), TOLERANCE);
    }

    @Test
    void softmaxAcceptsNegativeAxisAndRejectsWrongAxis() {
        ndarray a = np.array(new double[][] {{1, 2}, {3, 5}});
        assertEquals(np.softmax(a, 1).get(1, 0), np.softmax(a, -1).get(1, 0));
        assertEquals(np.softmax(a, 0).get(1, 0), np.softmax(a, -2).get(1, 0));
        assertThrows(OutOfBoundsException.class, () -> np.softmax(a, 2));
    }

    // ---- shape checks ----

    @Test
    void subtractChecksShapes() {
        // The smaller array first is the case that used to give a silent wrong answer.
        assertThrows(InvalidShapeException.class, () -> np.subtract(np.ones(1, 2), np.ones(2, 3)));
        assertThrows(InvalidShapeException.class, () -> np.subtract(np.ones(2, 3), np.ones(1, 2)));
    }

    @Test
    void divideChecksShapes() {
        assertThrows(InvalidShapeException.class, () -> np.divide(np.ones(1, 2), np.ones(2, 3)));
        assertThrows(InvalidShapeException.class, () -> np.divide(np.ones(2, 3), np.ones(1, 2)));
    }

    @Test
    void subtractAndDivideStillWorkOnEqualShapes() {
        ndarray a = np.array(new double[][] {{6, 8}});
        ndarray b = np.array(new double[][] {{2, 4}});
        assertEquals(4.0, np.subtract(a, b).get(0, 1));
        assertEquals(3.0, np.divide(a, b).get(0, 0));
    }

    // ---- log ----

    @Test
    void logIsExact() {
        ndarray r = np.log(np.array(new double[][] {{1, Math.E, 0}}));
        assertEquals(0.0, r.get(0, 0));
        assertEquals(1.0, r.get(0, 1), TOLERANCE);
        assertEquals(Double.NEGATIVE_INFINITY, r.get(0, 2));
    }

    // ---- array ----

    @Test
    void arrayCopiesItsInput() {
        double[][] data = {{1, 2}};
        ndarray a = np.array(data);
        data[0][0] = 99;
        assertEquals(1.0, a.get(0, 0));
        a.set(0, 1, 50);
        assertEquals(2.0, data[0][1]);
    }

    @Test
    void arrayRejectsRowsOfDifferentLengths() {
        assertThrows(InvalidShapeException.class, () -> np.array(new double[][] {{1, 2}, {3}}));
    }

    @Test
    void arrayAcceptsEmptyInput() {
        assertEquals(0, np.array(new double[][] {}).size());
    }

    // ---- slices ----

    @Test
    void basicSlicesStillWork() {
        ndarray a = np.arange(12).reshape(3, 4);
        ndarray part = a.get("1:, :2");
        assertArrayEquals(new int[] {2, 2}, part.shape());
        assertEquals(4.0, part.get(0, 0));
        assertEquals(9.0, part.get(1, 1));
        assertArrayEquals(new int[] {0, 4}, a.get("2:1, :").shape());
    }

    @Test
    void unsupportedSlicesGiveAClearError() {
        ndarray a = np.arange(12).reshape(3, 4);
        InvalidSliceException step = assertThrows(InvalidSliceException.class, () -> a.get(":, ::2"));
        assertTrue(step.getMessage().contains("steps are not supported yet"));

        InvalidSliceException negative = assertThrows(InvalidSliceException.class, () -> a.get("-1, :"));
        assertTrue(negative.getMessage().contains("negative indexes are not supported yet"));

        assertThrows(InvalidSliceException.class, () -> a.get("x, :"));
    }

    // ---- randn ----

    @Test
    void randnHasMeanZeroAndStandardDeviationOne() {
        ndarray a = np.randn(new Random(1), 200, 500);
        double mean = a.mean().item();
        double std = Math.sqrt(np.power(a.subtract(mean), 2).mean().item());
        assertEquals(0.0, mean, 0.02);
        assertEquals(1.0, std, 0.02);
    }

    @Test
    void randnWithTheSameSeedGivesTheSameNumbers() {
        assertEquals(np.randn(new Random(7), 2, 2).get(1, 1), np.randn(new Random(7), 2, 2).get(1, 1));
    }
}
