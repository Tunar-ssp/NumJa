package numja.nn;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import numja.ndarray;
import numja.np;

// Adam gives every weight its own step size. It keeps two moving averages:
//   mean   = the average gradient (the direction)
//   square = the average squared gradient (how big the gradients usually are)
// and moves by learningRate * mean / sqrt(square).
public class Adam extends Optimizer {
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPSILON = 1e-8;

    private final Map<Parameter, ndarray> means = new HashMap<>();
    private final Map<Parameter, ndarray> squares = new HashMap<>();
    private int steps = 0;

    public Adam(double learningRate) {
        super(learningRate);
    }

    @Override
    public void step(List<Parameter> parameters) {
        steps++;
        super.step(parameters);
    }

    @Override
    protected void update(Parameter p) {
        ndarray g = p.gradient;
        ndarray mean = average(means, p, g, BETA1);
        ndarray square = average(squares, p, g.mul(g), BETA2);
        // Both averages start at 0, so they are too small in the first steps. This corrects it.
        ndarray correctedMean = mean.div(1 - Math.pow(BETA1, steps));
        ndarray correctedSquare = square.div(1 - Math.pow(BETA2, steps));
        ndarray change = correctedMean.div(np.sqrt(correctedSquare).add(EPSILON));
        p.value = p.value.sub(change.mul(learningRate));
    }

    // average = beta * average + (1 - beta) * value
    private static ndarray average(Map<Parameter, ndarray> averages, Parameter p, ndarray value, double beta) {
        ndarray result = value.mul(1 - beta);
        if (averages.containsKey(p)) result = result.add(averages.get(p).mul(beta));
        averages.put(p, result);
        return result;
    }
}
