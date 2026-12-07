package com.tencent.angel.pytorch.unsafe;

import org.junit.Test;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;

import static org.junit.Assert.*;

public class UnsafePSBatchLoggingTest {
  @Test public void disabledDiagnosticsAreSilent() throws Exception {
    assertEquals("", run(false, null));
  }

  @Test public void enabledDiagnosticsReportOncePerInterval() throws Exception {
    String output = run(true, null);
    assertEquals(3, occurrences(output, "call=rowsGet"));
    assertEquals(2, occurrences(output, "batches="));
    assertTrue(output.contains("batches=1"));
    assertTrue(output.contains("batches=2"));
    assertFalse(output.contains("batches=3"));
  }

  @Test public void bufferedFileIsFlushedWithoutStdout() throws Exception {
    Path file = Files.createTempFile("unsafe-psf-", ".log");
    try {
      assertEquals("", run(false, file));
      String lines = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
      assertEquals(3, occurrences(lines, "call=rowsGet"));
      assertEquals(2, occurrences(lines, "batches="));
    } finally {
      Files.deleteIfExists(file);
    }
  }

  private static int occurrences(String text, String token) {
    int count = 0;
    for (int i = text.indexOf(token); i >= 0; i = text.indexOf(token, i + token.length())) count++;
    return count;
  }

  private static String run(boolean stdout, Path file) throws Exception {
    List<String> command = new ArrayList<>();
    command.add(System.getProperty("java.home") + "/bin/java");
    command.add("-cp");
    command.add(System.getProperty("java.class.path"));
    command.add("-Dangel.pytorch.unsafe.evidence.stdout=" + stdout);
    command.add("-Dangel.pytorch.unsafe.psf.reportEvery=2");
    if (file != null) command.add("-Dangel.pytorch.unsafe.psf.log=" + file.toAbsolutePath());
    command.add(UnsafePSBatchLoggingTest.class.getName());
    Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
    try {
      assertTrue("Logging child timed out", process.waitFor(20, TimeUnit.SECONDS));
      ByteArrayOutputStream output = new ByteArrayOutputStream();
      try (InputStream input = process.getInputStream()) {
        byte[] buffer = new byte[4096];
        int n;
        while ((n = input.read(buffer)) >= 0) output.write(buffer, 0, n);
      }
      String text = new String(output.toByteArray(), StandardCharsets.UTF_8);
      assertEquals(text, 0, process.exitValue());
      return text;
    } finally {
      process.destroyForcibly();
    }
  }

  public static void main(String[] args) {
    for (int i = 0; i < 3; i++) {
      try (UnsafePSBatch batch = UnsafePSBatch.begin()) {
        UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET);
      }
    }
  }
}
