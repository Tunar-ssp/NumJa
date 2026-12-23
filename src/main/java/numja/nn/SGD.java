package numja.nn;

import java.util.HashMap;
import java.util.Map;
import numja.ndarray;

// Stochastic gradient descent with momentum. Like a ball rolling downhill, it keeps part of its speed:
//   velocity = momentum * velocity + gradient
//   weight   = weight - learningRate * velocity
public class SGD extends Optimizer {
    private final double momentum;
    private final Map<Parameter, ndarray> velocities = new HashMap<>();

    public SGD(double learningRate, double momentum) {
        super(learningRate);
        this.momentum = momentum;
    }

    public SGD(double learningRate) {
        this(learningRate, 0);
    }

    @Override
    protected void update(Parameter p) {
        ndarray velocity = p.gradient;
        if (momentum != 0) {
            if (velocities.containsKey(p)) velocity = velocities.get(p).mul(momentum).add(p.gradient);
            velocities.put(p, velocity);
        }
        p.value = p.value.sub(velocity.mul(learningRate));
    }
}
