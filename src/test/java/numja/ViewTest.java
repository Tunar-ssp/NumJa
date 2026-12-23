package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import numja.exceptions.InvalidShapeException;
import numja.exceptions.OutOfBoundsException;
import org.junit.jupiter.api.Test;

class ViewTest {
    private final ndarray a = np.arange(24).reshape(2, 3, 4);

    @Test
    void stridesDescribeTheMemoryLayout() {
        assertArrayEquals(new int[] {12, 4, 1}, a.strides());
        assertArrayEquals(new int[] {1, 4, 12}, a.T().strides());
    }

    @Test
    void transposeReshapeAndSlicesShareMemory() {
        assertTrue(a.T().sharesMemory(a));
        assertTrue(a.reshape(6, 4).sharesMemory(a));
        assertTrue(a.get("1, :, 1:3").sharesMemory(a));
        // Splitting an axis of a transposed array still needs no copy, joining two does.
        assertTrue(a.T().reshape(2, 2, 3, 2).sharesMemory(a));
        assertFalse(a.T().reshape(24).sharesMemory(a));
    }

    @Test
    void changingAViewChangesTheOriginal() {
        a.T().set(new int[] {3, 2, 1}, 100);
        assertEquals(100.0, a.get(1, 2, 3));
        a.set("0, :", 7);
        assertEquals(7.0, a.get(0, 2, 1));
        assertEquals(12.0, a.get(1, 0, 0));
    }

    @Test
    void copiesDoNotShareMemory() {
        assertFalse(a.copy().sharesMemory(a));
        assertFalse(a.flatten().sharesMemory(a));
        assertFalse(a.astype(np.int64).sharesMemory(a));
    }

    @Test
    void assigningAnOverlappingViewReadsTheOldValues() {
        ndarray b = np.arange(5);
        b.set("1:5", b.get("0:4"));
        assertArrayEquals(new double[] {0, 0, 1, 2, 3}, b.toDoubleArray());
    }

    @Test
    void assignmentBroadcasts() {
        ndarray b = np.zeros(2, 3);
        b.set(":, :", np.array(1, 2, 3));
        assertEquals(3.0, b.get(1, 2));
        assertThrows(InvalidShapeException.class, () -> b.set(":, :", np.array(1, 2)));
    }

    @Test
    void broadcastViewsAreReadOnly() {
        ndarray wide = np.zeros(3).broadcastTo(2, 3);
        assertThrows(IllegalStateException.class, () -> wide.set(0, 0, 1));
        assertThrows(IllegalStateException.class, () -> wide.T().set(0, 0, 1));
    }

    @Test
    void negativeAndWrongIndexes() {
        assertEquals(23.0, a.get(-1, -1, -1));
        OutOfBoundsException e = assertThrows(OutOfBoundsException.class, () -> a.get(0, 3, 0));
        assertEquals("index 3 is out of bounds for axis 1 with size 3", e.getMessage());
        assertThrows(OutOfBoundsException.class, () -> a.get(0, 0));
    }

    @Test
    void broadcastErrorNamesBothShapes() {
        InvalidShapeException e = assertThrows(InvalidShapeException.class,
            () -> np.zeros(2, 3).add(np.zeros(4)));
        assertEquals("operands could not be broadcast together with shapes (2,3) (4,)", e.getMessage());
    }

    @Test
    void int64KeepsValuesThatDoubleCannotHold() {
        ndarray b = np.array(9007199254740993L);
        assertEquals(9007199254740993L, b.copy().add(0).getLong());
    }

    @Test
    void arrayAcceptsManyKindsOfInput() {
        assertEquals(np.int64, np.array(1, 2, 3).dtype());
        assertEquals(np.float64, np.array(1, 2.5).dtype());
        assertEquals(np.bool, np.array(true, false).dtype());
        assertEquals(np.float32, np.array(1f, 2f).dtype());
        ndarray deep = np.array(new int[][][] {{{1, 2}}, {{3, 4}}});
        assertArrayEquals(new int[] {2, 1, 2}, deep.shape());
        assertEquals(3.0, deep.get(1, 0, 0));
        assertEquals(0, np.array(5).ndim());
        assertArrayEquals(new int[] {0}, np.array().shape());
    }

    @Test
    void itemNeedsExactlyOneElement() {
        assertThrows(InvalidShapeException.class, () -> a.item());
        assertEquals(276.0, a.sum().item());
    }
}
