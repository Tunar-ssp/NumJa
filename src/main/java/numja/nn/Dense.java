package numja.nn;

import java.util.List;
import numja.ndarray;
import numja.np;

// Fully connected layer: output = input . W + b
public class Dense extends Layer {
    private final Parameter W;
    private final Parameter b;
    private ndarray input;

    // He start values, made for layers that are followed by ReLU.
    public Dense(int inputSize, int outputSize) {
        this(inputSize, outputSize, Math.sqrt(2.0 / inputSize));
    }

    private Dense(int inputSize, int outputSize, double standardDeviation) {
        // float32 is exact enough for training, and faster than float64.
        this.W = new Parameter("W", np.random.randn(inputSize, outputSize).mul(standardDeviation).astype(np.float32), true);
        this.b = new Parameter("b", np.zeros(new int[] {1, outputSize}, np.float32), true);
    }

    // Xavier start values, for layers followed by softmax, sigmoid or tanh.
    public static Dense xavier(int inputSize, int outputSize) {
        return new Dense(inputSize, outputSize, Math.sqrt(2.0 / (inputSize + outputSize)));
    }

    @Override
    public ndarray forward(ndarray input, boolean training) {
        this.input = input;
        return input.dot(W.value).add(b.value);
    }

    @Override
    public ndarray backward(ndarray gradient) {
        W.gradient = input.T().dot(gradient);
        // All samples use the same b, so its gradient is the sum over the samples.
        b.gradient = gradient.sum(0, true);
        return gradient.dot(W.value.T());
    }

    @Override
    public List<Parameter> parameters() {
        return List.of(W, b);
    }
}
