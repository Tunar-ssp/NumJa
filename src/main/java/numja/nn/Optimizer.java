package numja.nn;

import java.util.List;

public abstract class Optimizer {
    public double learningRate;

    protected Optimizer(double learningRate) {
        this.learningRate = learningRate;
    }

    public void step(List<Parameter> parameters) {
        for (Parameter p : parameters) {
            if (p.trainable) update(p);
        }
    }

    protected abstract void update(Parameter p);
}
