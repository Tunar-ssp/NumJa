package numja;

import java.util.Random;
import numja.exceptions.InvalidShapeException;

//Same seed gives the same numbers, but not the same as NumPy (Java uses another algorithm)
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

    public ndarray rand(int... shape) {
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextDouble();
        }
        return new ndarray(values, DType.float64, shape.clone());
    }

    public ndarray randn(int... shape) {
        double[] values = new double[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = rand.nextGaussian();
        }
        return new ndarray(values, DType.float64, shape.clone());
    }

    public ndarray randint(int low, int high, int... shape) {
        if (low >= high) throw new IllegalArgumentException("randint(): low must be smaller than high");
        long[] values = new long[Shapes.size(shape)];
        for (int i = 0; i < values.length; i++) {
            values[i] = low + (long) (rand.nextDouble() * ((long) high - low));
        }
        return new ndarray(values, DType.int64, shape.clone());
    }

    public ndarray permutation(int n) {
        long[] values = new long[n];
        for (int i = 0; i < n; i++) {
            //Fisher-Yates shuffle
            int j = rand.nextInt(i + 1);
            values[i] = values[j];
            values[j] = i;
        }
        return new ndarray(values, DType.int64, new int[] {n});
    }

    public void shuffle(ndarray a) {
        if (a.ndim() == 0) throw new InvalidShapeException("shuffle(): the array needs at least 1 dimension");
        a.assign(a.get(permutation(a.shape[0])));
    }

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

    public ndarray choice(int n, int size, boolean replace) {
        return choice(np.arange(n), size, replace);
    }
}
