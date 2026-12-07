package com.tencent.angel.pytorch.psf.sample;

public final class TimeFilterOp {

    public static final int LESS_THAN = 0;

    public static final int LESS_EQUAL = 1;

    public static final int GREATER_THAN = 2;

    public static final int GREATER_EQUAL = 3;

    public static final int EQUAL = 4;

    public static boolean keep(int op, long label, long endTime) {
        switch (op) {
            case LESS_THAN:
                return label < endTime;
            case LESS_EQUAL:
                return label <= endTime;
            case GREATER_THAN:
                return label > endTime;
            case GREATER_EQUAL:
                return label >= endTime;
            case EQUAL:
                return label == endTime;
            default:
                throw new IllegalArgumentException("Unsupported time filter op: " + op);
        }
    }
}
