package com.rockenhancer.sample;

import android.Manifest;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.PickVisualMediaRequest;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.content.FileProvider;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import com.google.android.material.slider.Slider;

import expo.modules.rockenhancer.RockenhancerModule;

public class MainActivity extends AppCompatActivity {
  private ImageView imgInput;
  private ImageView imgOutput;
  private TextView txtStatus;
  private Slider sliderFactor1;
  private Slider sliderFactor2;
  private Slider sliderFactor3;
  private TextView txtFactor1Value;
  private TextView txtFactor2Value;
  private TextView txtFactor3Value;

  private Uri selectedInputUri;
  private Uri pendingCameraUri;
  private String processedOutputPath;

  private final ExecutorService worker = Executors.newSingleThreadExecutor();

  private ActivityResultLauncher<Uri> takePictureLauncher;
  private ActivityResultLauncher<PickVisualMediaRequest> pickImageLauncher;
  private ActivityResultLauncher<String> requestCameraPermissionLauncher;
  private ActivityResultLauncher<String> requestWritePermissionLauncher;

  @Override
  protected void onCreate(Bundle savedInstanceState) {
    super.onCreate(savedInstanceState);
    setContentView(R.layout.activity_main);

    imgInput = findViewById(R.id.imgInput);
    imgOutput = findViewById(R.id.imgOutput);
    txtStatus = findViewById(R.id.txtStatus);
    sliderFactor1 = findViewById(R.id.sliderFactor1);
    sliderFactor2 = findViewById(R.id.sliderFactor2);
    sliderFactor3 = findViewById(R.id.sliderFactor3);
    txtFactor1Value = findViewById(R.id.txtFactor1Value);
    txtFactor2Value = findViewById(R.id.txtFactor2Value);
    txtFactor3Value = findViewById(R.id.txtFactor3Value);

    Button btnTakePhoto = findViewById(R.id.btnTakePhoto);
    Button btnPickGallery = findViewById(R.id.btnPickGallery);
    Button btnProcessYxx = findViewById(R.id.btnProcessYxx);
    Button btnProcessLxx = findViewById(R.id.btnProcessLxx);
    Button btnSaveResult = findViewById(R.id.btnSaveResult);

    setupFactorSliders();
    setupActivityResultLaunchers();

    btnTakePhoto.setOnClickListener(v -> startCameraFlow());
    btnPickGallery.setOnClickListener(v -> pickFromGallery());
    btnProcessYxx.setOnClickListener(v -> processCurrentImage("yxx"));
    btnProcessLxx.setOnClickListener(v -> processCurrentImage("lxx"));
    btnSaveResult.setOnClickListener(v -> saveProcessedImageToGallery());
  }

  private void setupActivityResultLaunchers() {
    takePictureLauncher = registerForActivityResult(new ActivityResultContracts.TakePicture(), success -> {
      if (Boolean.TRUE.equals(success) && pendingCameraUri != null) {
        selectedInputUri = pendingCameraUri;
        imgInput.setImageURI(selectedInputUri);
        txtStatus.setText("Photo captured. Ready to process.");
      }
    });

    pickImageLauncher = registerForActivityResult(new ActivityResultContracts.PickVisualMedia(), uri -> {
      if (uri != null) {
        selectedInputUri = uri;
        imgInput.setImageURI(uri);
        txtStatus.setText("Gallery image selected. Ready to process.");
      }
    });

    requestCameraPermissionLauncher = registerForActivityResult(
      new ActivityResultContracts.RequestPermission(),
      granted -> {
        if (Boolean.TRUE.equals(granted)) {
          launchCameraCapture();
        } else {
          toast("Camera permission denied.");
        }
      }
    );

    requestWritePermissionLauncher = registerForActivityResult(
      new ActivityResultContracts.RequestPermission(),
      granted -> {
        if (Boolean.TRUE.equals(granted)) {
          saveProcessedImageToGallery();
        } else {
          toast("Storage permission denied.");
        }
      }
    );
  }

  private void startCameraFlow() {
    if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
      launchCameraCapture();
    } else {
      requestCameraPermissionLauncher.launch(Manifest.permission.CAMERA);
    }
  }

  private void launchCameraCapture() {
    try {
      File photoFile = new File(getCacheDir(), "camera_" + System.currentTimeMillis() + ".jpg");
      pendingCameraUri = FileProvider.getUriForFile(
        this,
        getPackageName() + ".fileprovider",
        photoFile
      );
      takePictureLauncher.launch(pendingCameraUri);
    } catch (Exception e) {
      toast("Unable to open camera: " + e.getMessage());
    }
  }

  private void pickFromGallery() {
    pickImageLauncher.launch(
      new PickVisualMediaRequest.Builder()
        .setMediaType(ActivityResultContracts.PickVisualMedia.ImageOnly.INSTANCE)
        .build()
    );
  }

  private void processCurrentImage(@NonNull String mode) {
    if (selectedInputUri == null) {
      toast("Pick or capture an image first.");
      return;
    }

    txtStatus.setText("Processing image with mode " + mode + "...");
    float[] factors = readFactorValues();

    worker.execute(() -> {
      try {
        File inputFile = materializeInput(selectedInputUri);
        File outputFile = new File(getCacheDir(), "out_" + System.currentTimeMillis() + ".jpg");

        int code = RockenhancerModule.processPreviewNativeSync(
          inputFile.getAbsolutePath(),
          outputFile.getAbsolutePath(),
          1980,
          50,
          mode,
          factors
        );

        if (code != 0) {
          throw new IOException("Native processing failed with code " + code);
        }

        processedOutputPath = outputFile.getAbsolutePath();
        Uri outputUri = Uri.fromFile(outputFile);

        runOnUiThread(() -> {
          imgOutput.setImageURI(outputUri);
          txtStatus.setText("Processed successfully: " + processedOutputPath);
        });
      } catch (Exception e) {
        runOnUiThread(() -> txtStatus.setText("Processing error: " + e.getMessage()));
      }
    });
  }

  private void setupFactorSliders() {
    sliderFactor1.addOnChangeListener((slider, value, fromUser) -> txtFactor1Value.setText(formatFactor(value)));
    sliderFactor2.addOnChangeListener((slider, value, fromUser) -> txtFactor2Value.setText(formatFactor(value)));
    sliderFactor3.addOnChangeListener((slider, value, fromUser) -> txtFactor3Value.setText(formatFactor(value)));

    txtFactor1Value.setText(formatFactor(sliderFactor1.getValue()));
    txtFactor2Value.setText(formatFactor(sliderFactor2.getValue()));
    txtFactor3Value.setText(formatFactor(sliderFactor3.getValue()));
  }

  private float[] readFactorValues() {
    return new float[]{
      roundToStep(sliderFactor1.getValue()),
      roundToStep(sliderFactor2.getValue()),
      roundToStep(sliderFactor3.getValue())
    };
  }

  private static float roundToStep(float value) {
    return Math.round(value * 10.0f) / 10.0f;
  }

  private static String formatFactor(float value) {
    return String.format(Locale.US, "%.1f", roundToStep(value));
  }

  private File materializeInput(@NonNull Uri sourceUri) throws IOException {
    File inputCopy = new File(getCacheDir(), "input_" + System.currentTimeMillis() + ".jpg");
    ContentResolver resolver = getContentResolver();
    try (InputStream in = resolver.openInputStream(sourceUri);
         OutputStream out = new FileOutputStream(inputCopy)) {
      if (in == null) {
        throw new IOException("Cannot open input stream for URI: " + sourceUri);
      }
      copy(in, out);
    }
    return inputCopy;
  }

  private void saveProcessedImageToGallery() {
    if (processedOutputPath == null) {
      toast("Process an image first.");
      return;
    }

    if (Build.VERSION.SDK_INT <= 28 &&
      ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED) {
      requestWritePermissionLauncher.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE);
      return;
    }

    worker.execute(() -> {
      File source = new File(processedOutputPath);
      if (!source.exists()) {
        runOnUiThread(() -> toast("Processed file not found."));
        return;
      }

      try {
        ContentValues values = new ContentValues();
        String fileName = "rockenhancer_" + System.currentTimeMillis() + ".jpg";
        values.put(MediaStore.Images.Media.DISPLAY_NAME, fileName);
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg");
        if (Build.VERSION.SDK_INT >= 29) {
          values.put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/RockenhancerSample");
          values.put(MediaStore.Images.Media.IS_PENDING, 1);
        }

        ContentResolver resolver = getContentResolver();
        Uri collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI;
        Uri itemUri = resolver.insert(collection, values);
        if (itemUri == null) {
          throw new IOException("Failed to create gallery entry.");
        }

        try (InputStream in = new FileInputStream(source);
             OutputStream out = resolver.openOutputStream(itemUri, "w")) {
          if (out == null) {
            throw new IOException("Failed to open output stream.");
          }
          copy(in, out);
        }

        if (Build.VERSION.SDK_INT >= 29) {
          ContentValues done = new ContentValues();
          done.put(MediaStore.Images.Media.IS_PENDING, 0);
          resolver.update(itemUri, done, null, null);
        }

        runOnUiThread(() -> txtStatus.setText("Saved to gallery: " + itemUri));
      } catch (Exception e) {
        runOnUiThread(() -> txtStatus.setText("Save error: " + e.getMessage()));
      }
    });
  }

  private static void copy(@NonNull InputStream in, @NonNull OutputStream out) throws IOException {
    byte[] buffer = new byte[8192];
    int read;
    while ((read = in.read(buffer)) != -1) {
      out.write(buffer, 0, read);
    }
  }

  private void toast(@NonNull String message) {
    Toast.makeText(this, message, Toast.LENGTH_SHORT).show();
  }

  @Override
  protected void onDestroy() {
    super.onDestroy();
    worker.shutdown();
  }
}
