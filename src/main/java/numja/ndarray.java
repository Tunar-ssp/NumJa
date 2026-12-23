package numja;
import numja.exceptions.*;

public class ndarray{
    private int rows;
    private int columns;
    private double[][] data;

    ndarray(int rows, int columns) {
        this.rows = rows;
        this.columns = columns;
        this.data = new double[rows][columns];
    }

    ndarray(double[][] data) {
        this.rows = data.length;
        this.columns = data.length == 0 ? 0 : data[0].length;
        this.data = data;
    }


    // Turns one part of a slice into {start, end}. "1:3" -> {1,3},  ":" -> {0,maxSize},  "3" -> {3,4}
    private int[] parsePart(String part, int maxSize){
        String[] nums = part.split(":", -1);

        if (nums.length > 2) {
            throw new InvalidSliceException("Slice \"" + part + "\": steps are not supported yet");
        }
        if (nums.length == 1) {
            int index = parseIndex(part, part);
            return new int[] {index, index + 1};
        }

        int start = nums[0].isEmpty() ? 0 : parseIndex(nums[0], part);
        int end = nums[1].isEmpty() ? maxSize : parseIndex(nums[1], part);
        // Like NumPy, "2:1" is an empty slice and not an error.
        return new int[] {start, Math.max(start, end)};
    }

    private int parseIndex(String text, String part) {
        int index;
        try {
            index = Integer.parseInt(text);
        } catch (NumberFormatException e) {
            throw new InvalidSliceException("Slice \"" + part + "\": \"" + text + "\" is not a whole number");
        }
        if (index < 0) {
            throw new InvalidSliceException("Slice \"" + part + "\": negative indexes are not supported yet");
        }
        return index;
    }


    //Here we override toString function  in String
    //Normally when we execute  System.out.println() it would call toString(from String class ) and execute it (print memory address at the end) 
    //But here we replace it with our own function
    @Override
    public String toString(){
        String res="";
        for(int i=0;i<rows;i++){
            res +="[ ";
            for(int j=0;j<columns;j++){
                res+=data[i][j] + " ";
            }
            res +="]\n";
        }
        return res;
    }

    public int[] shape(){
        return new int[] {rows,columns};
    }

    public int size(){
        return rows * columns;
    }
  
    //I am gonna use this for Matrix multiplication
    //They cannot be reached from outside
    double[][] raw() {
        return data;
    }
    double[] flattenedData() {
        double[] flat = new double[rows * columns];
        int index = 0;

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                flat[index++] = data[i][j];
            }
        }

    return flat;
    }





    //---------------------------Get----------------------
    public double get(int r,int c){
        return data[r][c];
    }



    public ndarray get(String slice){
        slice = slice.replaceAll("\\s", "");

        String[] parts= slice.split(",");

        if (parts.length < 1 || parts.length > 2){
            throw new InvalidShapeException("Slice must have 1 or 2 parts, got " + parts.length);
        }
        String rowpart = parts[0];
        String columnpart=(parts.length == 2 && !parts[1].isEmpty()) ? parts[1] : ":";

        int[] rowRange = parsePart(rowpart, rows);
        int[] colRange = parsePart(columnpart, columns);
        
        int rowStart = rowRange[0];
        int rowEnd = rowRange[1];
        int colStart = colRange[0];
        int colEnd = colRange[1];
        
        if (rowStart < 0 || rowEnd > rows || colStart < 0 || colEnd > columns) {
            throw new OutOfBoundsException("Slice out of bounds: rows [" + rowStart + ":" + rowEnd + "] cols [" + colStart + ":" + colEnd + "] for shape " + rows + "x" + columns);
        }
        
        ndarray result = new ndarray(rowEnd - rowStart, colEnd - colStart);
        
        for(int i = rowStart; i < rowEnd; i++){
            for(int j = colStart; j < colEnd; j++){
                result.data[i - rowStart][j - colStart] = data[i][j];
            }
        }
        return result;
    }
    public void set(int i, int j, double val) {
        if (i < 0 || i >= rows || j < 0 || j >= columns) {
            throw new OutOfBoundsException("Index (" + i + ", " + j + ") out of bounds for array of shape (" + rows + ", " + columns + ")");
        }
        this.data[i][j] = val;
    }



    public double max(){

        if (rows==0 || columns == 0) {
        throw new IllegalStateException("max(): Array is empty");
        }else{
        double res=data[0][0];
        for(int i=0;i<rows;i++){
            for(int j=0;j<columns;j++){
                if(res<data[i][j]){res=data[i][j];}
            }
            }
        return res;
        }
        
    }
    public double min(){

        if (rows==0 || columns == 0) {
        throw new IllegalStateException("max(): Array is empty");
        }else{
        double res=data[0][0];
        for(int i=0;i<rows;i++){
            for(int j=0;j<columns;j++){
                if(res>data[i][j]){res=data[i][j];}
            }
        }
        return res;
        }
        
    }
    public double sum(){
        
        //TODO:exceptions 
        //if 


        double total=0;
        
        for(int i=0;i<rows;i++){
            for(int j=0;j<columns;j++){
                total+=data[i][j];
            }
        
        }
        return total;
    }

    public double mean(){
        int totalElements=rows*columns;

        double result=sum()/totalElements;
        
        return result; 

    }
    
    //---Bridges---
    public ndarray add(double val) {
        return np.add(this, val); 
    }
    public ndarray add(ndarray val) {
        return np.add(this, val);
    }

    public ndarray subtract(double val) {
        return np.subtract(this, val);
    }
    public ndarray subtract(ndarray val) {
        return np.subtract(this, val);
    }

    public ndarray multiply(double val) {
        return np.multiply(this, val);
    }
    public ndarray multiply(ndarray val) {
        return np.multiply(this, val);
    }

    public ndarray divide(double val) {
        return np.divide(this, val);
    }
    public ndarray divide(ndarray val) {
        return np.divide(this, val);
    }
    public int argmax() {
    return np.argmax(this);
    }
    










    //I could use void and make it more faster but it would cost me some ease of use in the future
    //And in small project like that it doesnot matter to much so: 
    public ndarray transpose(){
        if (rows==0 || columns == 0) {throw new IllegalStateException("transpose(): Array is empty");}

        double[][] transposed= new double[columns][rows];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                transposed[j][i] = data[i][j];
            }
    }
        return new ndarray(transposed);


    } 
    
    public ndarray reshape(int target_row,int target_column){
        int totalElements=rows*columns;
        int target_element=target_row*target_column;

        if (totalElements!=target_element){
            throw new ReshapeException(
                "Cannot reshape NumJa array: "+totalElements+
                " elements do not match up with new shape: (" +target_row+","+target_column+")"
            );
        }

        double[][] reshaped_array = new double[target_row][target_column];
        int index=0;
        for(int i=0;i<rows;i++){
            for(int j=0;j<columns;j++){
            reshaped_array[index/target_column][index%target_column]=data[i][j];
            index++;
            }
        }

        return new ndarray(reshaped_array);
    }
    public ndarray flatten() {
        return reshape(1, rows * columns);
    }
    public ndarray copy() {
    double[][] newData = new double[rows][columns];

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < columns; j++) {
            newData[i][j] = this.data[i][j];
        }
    }
    return new ndarray(newData);
}


}

