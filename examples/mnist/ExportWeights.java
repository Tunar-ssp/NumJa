package mnist;

import java.io.IOException;
import java.nio.file.Path;
import numja.nn.CoreJa;

public class ExportWeights {
    public static void main(String[] args) throws IOException {
        CoreJa model = TrainMnist.newModel();
        model.load(TrainMnist.MODEL_FOLDER);
        model.exportToJSON(Path.of("weights.json"));
        System.out.println("Wrote weights.json");
    }
}
