package numja;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

// NumJa cannot give the same random numbers as NumPy, so these tests check the properties.
class RandomTest {
    private final RandomGenerator random = new RandomGenerator(1);

    @Test
    void theSameSeedGivesTheSameNumbers() {
        np.random.seed(5);
        ndarray first = np.random.rand(3, 4);
        np.random.seed(5);
        assertTrue(np.arrayEqual(first, np.random.rand(3, 4)));
    }

    @Test
    void randIsUniform() {
        ndarray a = random.rand(100, 1000);
        assertTrue(a.min().item() >= 0 && a.max().item() < 1);
        assertEquals(0.5, a.mean().item(), 0.01);
        assertEquals(1.0 / 12, a.var().item(), 0.001);
    }

    @Test
    void randnIsNormal() {
        ndarray a = random.randn(100, 1000);
        assertEquals(0.0, a.mean().item(), 0.02);
        assertEquals(1.0, a.std().item(), 0.02);
    }

    @Test
    void randintIncludesLowButNotHigh() {
        ndarray a = random.randint(-2, 3, 1000);
        assertEquals(np.int64, a.dtype());
        assertTrue(np.arrayEqual(np.array(-2, -1, 0, 1, 2), np.unique(a)));
        assertThrows(IllegalArgumentException.class, () -> random.randint(3, 3, 1));
    }

    @Test
    void shuffleKeepsRowsTogether() {
        ndarray a = np.arange(200).reshape(100, 2);
        ndarray original = a.copy();
        random.shuffle(a);
        assertTrue(!np.arrayEqual(a, original));
        assertTrue(np.arrayEqual(np.sort(a, 0), original));
        assertTrue(a.get(":, 1").sub(a.get(":, 0")).eq(1).all().itemLong() == 1);
    }

    @Test
    void choice() {
        ndarray a = np.array(10, 20, 30, 40);
        ndarray all = random.choice(a, 4, false);
        assertTrue(np.arrayEqual(a, np.sort(all)));
        assertArrayEquals(new int[] {50}, random.choice(a, 50).shape());
        assertThrows(IllegalArgumentException.class, () -> random.choice(a, 5, false));
    }
}
