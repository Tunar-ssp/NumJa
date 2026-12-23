package numja.nn;

import numja.RandomGenerator;
import numja.exceptions.InvalidShapeException;
import numja.ndarray;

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

    public Dataset take(ndarray indexes) {
        return new Dataset(x.get(indexes), y.get(indexes));
    }

    public Dataset range(int start, int stop) {
        String rows = start + ":" + stop;
        return new Dataset(x.get(rows), y.get(rows));
    }

    public Dataset[] split(int validationSize, RandomGenerator random) {
        ndarray order = random.permutation(size());
        return new Dataset[] {take(order.get(validationSize + ":")), take(order.get(":" + validationSize))};
    }
}
