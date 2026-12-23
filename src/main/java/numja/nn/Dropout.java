package numja.nn;

import numja.ndarray;
import numja.np;

// Sets random values to 0 during training, so the network cannot rely on single neurons.
public class Dropout extends Layer {
    private final double keep;
    private ndarray mask;

    // rate is the part that is dropped, for example 0.2.
    public Dropout(double rate) {
        if (rate < 0 || rate >= 1) throw new IllegalArgumentException("Dropout: rate must be from 0 up to (not including) 1");
        this.keep = 1 - rate;
    }

    @Override
    public ndarray forward(ndarray input, boolean training) {
        if (!training) {
            mask = null;
            return input;
        }
        // Dividing by keep makes the kept values bigger, so the average stays the same as without dropout.
        mask = np.random.rand(input.shape()).lt(keep).astype(input.dtype()).div(keep);
        return input.mul(mask);
    }

    @Override
    public ndarray backward(ndarray gradient) {
        return mask == null ? gradient : gradient.mul(mask);
    }
}
