package numja;

import java.util.Random;
import numja.exceptions.InvalidShapeException;

// Random arrays, used as np.random. The same seed always gives the same numbers,
// but not the numbers that NumPy gives, because Java uses another algorithm.
public class RandomGenerator {
    private Random rand;

    public RandomGenerator() {
        this.rand = new Random();
    }

    public RandomGenerator(long seed) {
        this.rand = new Random(seed);
    }

    public void seed(long seed) {
        this.rand = new Random(seed);
    }

    // Uniform numbers: 0 <= x < 1
    public ndarray rand(int... shape) {
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextDouble();
        }
        return new ndarray(values, DType.float64, shape.clone());
    }

    // Normal distribution with mean 0 and standard deviation 1
    public ndarray randn(int... shape) {
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextGaussian();
        }
        return new ndarray(values, DType.float64, shape.clone());
    }

    // Whole numbers: low <= x < high
    public ndarray randint(int low, int high, int... shape) {
        if (low >= high) throw new IllegalArgumentException("randint(): low must be smaller than high");
        long[] values = new long[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = low + (long) (rand.nextDouble() * ((long) high - low));
        }
        return new ndarray(values, DType.int64, shape.clone());
    }

    // 0, 1, ..., n-1 in random order
    public ndarray permutation(int n) {
        long[] values = new long[n];
        for (int i = 0; i < n; i++) {
            // "Inside-out" Fisher-Yates: put i at a random place, and move the old value to the end.
            int j = rand.nextInt(i + 1);
            values[i] = values[j];
            values[j] = i;
        }
        return new ndarray(values, DType.int64, new int[] {n});
    }

    // Changes the order of the rows inside the array itself.
    public void shuffle(ndarray a) {
        if (a.ndim() == 0) throw new InvalidShapeException("shuffle(): the array needs at least 1 dimension");
        a.assign(a.get(permutation(a.shape[0])));
    }

    // Picks "size" values from a 1-dimensional array.
    public ndarray choice(ndarray a, int size, boolean replace) {
        if (a.ndim() != 1) throw new InvalidShapeException("choice(): a must be 1-dimensional");
        int n = a.shape[0];
        if (n == 0 && size > 0) throw new IllegalArgumentException("choice(): a cannot be empty");
        if (replace) return a.get(size == 0 ? permutation(0) : randint(0, n, size));
        if (size > n) {
            throw new IllegalArgumentException("choice(): cannot take a larger sample than the array when replace is false");
        }
        return a.get(permutation(n).get(":" + size));
    }

    public ndarray choice(ndarray a, int size) {
        return choice(a, size, true);
    }

    // Picks from 0, 1, ..., n-1
    public ndarray choice(int n, int size, boolean replace) {
        return choice(np.arange(n), size, replace);
    }
}
