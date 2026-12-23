package numja.nn;

import java.util.List;
import numja.ndarray;

// One step of a network. The input has one row per sample.
public abstract class Layer {
    // Calculates the output, and remembers what backward() will need.
    // training is true while learning. Dropout and BatchNorm behave differently then.
    public abstract ndarray forward(ndarray input, boolean training);

    // Gets the gradient of the loss for this layer's output. Returns the gradient for its input,
    // and sets the gradients of its parameters. This is the chain rule, one layer at a time.
    public abstract ndarray backward(ndarray gradient);

    public List<Parameter> parameters() {
        return List.of();
    }
}
