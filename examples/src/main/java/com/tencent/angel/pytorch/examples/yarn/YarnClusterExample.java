package com.tencent.angel.pytorch.examples.yarn;

import com.tencent.angel.spark.context.PSContext$;
import org.apache.spark.SparkContext;
import org.apache.spark.SparkContext$;
import java.lang.reflect.InvocationTargetException;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import scala.Option;

/**
 * Runs an existing algorithm example on a real Spark-on-YARN / Angel-on-YARN cluster.
 * Unlike the local-cluster wrapper this does not force a local Spark master and does
 * not override {@code angel.deploy.mode}, so the parameter servers are launched as
 * YARN containers by Angel itself.
 */
public final class YarnClusterExample {
  private static final Map<String, String> ENTRIES = new HashMap<>();
  static {
    String supervised = "com.tencent.angel.pytorch.examples.supervised.cluster.";
    String unsupervised = "com.tencent.angel.pytorch.examples.unsupervised.cluster.";
    for (String name : new String[]{"Recommendation", "GCN", "GraphSage", "GAT", "RGCN",
        "EdgePropGCN", "BiGCN", "HAN", "IGMC", "Aggregator", "HeteAggregator", "GAMLP"}) {
      ENTRIES.put(name, supervised + name + "Example");
    }
    for (String name : new String[]{"DGI", "BiGraphSage", "HGAT", "GATNE"}) {
      ENTRIES.put(name, unsupervised + name + "Example");
    }
  }

  private YarnClusterExample() { }

  public static void main(String[] args) throws Throwable {
    if (args.length < 2) {
      throw new IllegalArgumentException("Expected entry name, master and algorithm key:value arguments");
    }
    String entry = ENTRIES.get(args[0]);
    if (entry == null) throw new IllegalArgumentException("Unsupported example entry: " + args[0]);
    if (!"yarn".equals(args[1])) {
      throw new IllegalArgumentException("Only the yarn master is supported by this wrapper");
    }
    String[] forwarded = Arrays.copyOfRange(args, 2, args.length + 1);
    forwarded[forwarded.length - 1] = "mode:yarn";
    Throwable failure = null;
    try {
      Class<?> target = Class.forName(entry);
      target.getMethod("main", String[].class).invoke(null, (Object) forwarded);
    } catch (InvocationTargetException e) {
      failure = e.getCause();
      throw failure;
    } catch (Throwable t) {
      failure = t;
      throw t;
    } finally {
      Throwable cleanup = null;
      try { PSContext$.MODULE$.stop(); } catch (Throwable t) { cleanup = t; }
      try {
        Option<SparkContext> active = SparkContext$.MODULE$.getActive();
        if (active.isDefined()) active.get().stop();
      } catch (Throwable t) {
        if (cleanup == null) cleanup = t; else cleanup.addSuppressed(t);
      }
      if (cleanup != null) {
        if (failure != null) failure.addSuppressed(cleanup); else throw cleanup;
      }
    }
    System.out.println("YARN_CLUSTER_CASE_OK " + args[0]);
  }
}
