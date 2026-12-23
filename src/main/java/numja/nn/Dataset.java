package numja.nn;

import numja.RandomGenerator;
import numja.exceptions.InvalidShapeException;
import numja.ndarray;

// Samples with their labels: row i of x belongs to y[i].
public class Dataset {
    public final ndarray x;
    public final ndarray y;

    public Dataset(ndarray x, ndarray y) {
        if (x.shape()[0] != y.shape()[0]) {
            throw new InvalidShapeException("Dataset: " + x.shape()[0] + " samples but " + y.shape()[0] + " labels");
        }
        this.x = x;
        this.y = y;
    }

    public int size() {
        return y.shape()[0];
    }

    // The samples with these row numbers.
    public Dataset take(ndarray indexes) {
        return new Dataset(x.get(indexes), y.get(indexes));
    }

    // Rows start up to (not including) stop, without a copy.
    public Dataset range(int start, int stop) {
        String rows = start + ":" + stop;
        return new Dataset(x.get(rows), y.get(rows));
    }

    // Splits into {training, validation}. The validation samples are chosen at random.
    public Dataset[] split(int validationSize, RandomGenerator random) {
        ndarray order = random.permutation(size());
        return new Dataset[] {take(order.get(validationSize + ":")), take(order.get(":" + validationSize))};
    }
}
