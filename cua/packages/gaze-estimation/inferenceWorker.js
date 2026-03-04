import { FilesetResolver, FaceLandmarker } from "@mediapipe/tasks-vision";
import * as ort from "onnxruntime-web/webgpu";
import cvReadyPromise from "@techstark/opencv-js";
// import ortWasmThreadedUrl from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url";
// import ortWasmThreadedModuleUrl from "../../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs?url";

if (typeof globalThis.OffscreenCanvas !== "undefined" && typeof globalThis.HTMLCanvasElement === "undefined") {
  globalThis.HTMLCanvasElement = globalThis.OffscreenCanvas;
}

if (!ort?.env?.wasm) {
  throw new Error("Failed to load onnxruntime-web WASM backend.");
}

ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = "/ort/";
const threads = typeof navigator !== "undefined" ? Math.min(4, Math.max(2, Math.ceil(navigator.hardwareConcurrency / 2))) : 2;
ort.env.wasm.numThreads = threads;

let cv = null;

self.addEventListener("error", (event) => {
  const message = event.message || event.error?.message || "Unknown worker error";
  const stack = event.error?.stack;
  try {
    self.postMessage({
      type: "error",
      message: `Worker runtime error: ${message}`,
      stack,
    });
  } catch (_) {
    // ignore postMessage failures
  }
  event.preventDefault();
});

self.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  const message = typeof reason === "string" ? reason : reason?.message || "Unhandled promise rejection";
  const stack = reason?.stack;
  try {
    self.postMessage({
      type: "error",
      message: `Worker unhandled rejection: ${message}`,
      stack,
    });
  } catch (_) {
    // ignore postMessage failures
  }
  event.preventDefault();
});

const MIN_INFERENCE_INTERVAL = 0;

const CAMERA_MATRIX = [
  [1.49454593e3, 0.0, 9.55794289e2],
  [0.0, 1.49048883e3, 5.18040731e2],
  [0.0, 0.0, 1.0],
];

const CAMERA_DISTORTION = [0.08599595, -0.37972518, -0.0059906, -0.00468435, 0.45227431];

const EYE_ROI_SIZE = [36, 60];
const FOCAL_LENGTH_NORM = 960;
const DISTANCE_NORM = 600;

const GENERIC_3D_FACE_COORDINATES = [
  [-45.0967681126441, -21.3128582097374, 21.3128582097374, 45.0967681126441, -26.2995769055718, 26.2995769055718],
  [-0.483773045049757, 0.483773045049757, 0.483773045049757, -0.483773045049757, 68.5950352778326, 68.5950352778326],
  [2.39702984214363, -2.39702984214363, -2.39702984214363, 2.39702984214363, -9.86076131526265e-32, -9.86076131526265e-32],
];

function createCanvas(width = 1, height = 1) {
  if (typeof OffscreenCanvas !== "undefined") {
    return new OffscreenCanvas(width, height);
  }

  if (typeof document !== "undefined" && document?.createElement) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    return canvas;
  }

  if (typeof globalThis !== "undefined" && globalThis.document?.createElement) {
    const canvas = globalThis.document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    return canvas;
  }

  return null;
}

class MixedNormalizer {
  constructor() {
    this.focalLengthNorm = FOCAL_LENGTH_NORM;
    this.distanceNorm = DISTANCE_NORM;
    this.eyeRoiSize = EYE_ROI_SIZE;
    this.cameraMatrix = CAMERA_MATRIX;
    this.cameraDistortion = CAMERA_DISTORTION;
    this.generic3dFaceCoordinates = GENERIC_3D_FACE_COORDINATES;
    this.faceLandmarker = null;
    this.isInitialized = false;
    this.cameraMatrixMat = null;
    this.cameraDistortionMat = null;
    this.cameraInverse = null;
    this.cameraInverseMat = null;
    this.cameraNorm = [
      [this.focalLengthNorm, 0, this.eyeRoiSize[0] / 2],
      [0, this.focalLengthNorm, this.eyeRoiSize[1] / 2],
      [0, 0, 1],
    ];
    this.undistortedCanvas = null;
    this.grayFrameMat = null;
    this.eyeWarpedMat = null;
    this.transformMat = null;
    this.frameRgbaMat = null;
    this.frameRgbMat = null;
    this.undistortedMat = null;
  }

  ensureFrameResources(width, height) {
    if (!this.undistortedCanvas) {
      this.undistortedCanvas = createCanvas(width, height);
      if (!this.undistortedCanvas) {
        throw new Error(
          "Canvas APIs are not available in this browser; eye tracking requires OffscreenCanvas support.",
        );
      }
    }

    if (this.undistortedCanvas.width !== width || this.undistortedCanvas.height !== height) {
      this.undistortedCanvas.width = width;
      this.undistortedCanvas.height = height;
    }

    if (!this.frameRgbaMat || this.frameRgbaMat.cols !== width || this.frameRgbaMat.rows !== height) {
      if (this.frameRgbaMat) {
        this.frameRgbaMat.delete();
      }
      this.frameRgbaMat = new cv.Mat(height, width, cv.CV_8UC4);
    }

    if (!this.frameRgbMat || this.frameRgbMat.cols !== width || this.frameRgbMat.rows !== height) {
      if (this.frameRgbMat) {
        this.frameRgbMat.delete();
      }
      this.frameRgbMat = new cv.Mat(height, width, cv.CV_8UC3);
    }

    if (!this.undistortedMat || this.undistortedMat.cols !== width || this.undistortedMat.rows !== height) {
      if (this.undistortedMat) {
        this.undistortedMat.delete();
      }
      this.undistortedMat = new cv.Mat(height, width, cv.CV_8UC3);
    }

    if (!this.grayFrameMat || this.grayFrameMat.cols !== width || this.grayFrameMat.rows !== height) {
      if (this.grayFrameMat) {
        this.grayFrameMat.delete();
      }
      this.grayFrameMat = new cv.Mat(height, width, cv.CV_8UC1);
    }
  }

  async initialize() {
    if (!cvReadyPromise) {
      throw new Error("OpenCV loader was not initialized.");
    }

    cv = await cvReadyPromise;

    if (!cv || !cv.solvePnP) {
      throw new Error("OpenCV.js not loaded or solvePnP not available.");
    }

    this.cameraMatrixMat = cv.matFromArray(3, 3, cv.CV_64FC1, this.cameraMatrix.flat());
    this.cameraDistortionMat = cv.matFromArray(1, 5, cv.CV_64FC1, this.cameraDistortion);
    this.cameraInverseMat = new cv.Mat();
    cv.invert(this.cameraMatrixMat, this.cameraInverseMat, cv.DECOMP_LU);
    this.cameraInverse = [
      [this.cameraInverseMat.data64F[0], this.cameraInverseMat.data64F[1], this.cameraInverseMat.data64F[2]],
      [this.cameraInverseMat.data64F[3], this.cameraInverseMat.data64F[4], this.cameraInverseMat.data64F[5]],
      [this.cameraInverseMat.data64F[6], this.cameraInverseMat.data64F[7], this.cameraInverseMat.data64F[8]],
    ];
    this.eyeWarpedMat = new cv.Mat(this.eyeRoiSize[1], this.eyeRoiSize[0], cv.CV_8UC1);
    this.transformMat = new cv.Mat(3, 3, cv.CV_64FC1);

    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
    );

    this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: "/face_landmarker.task",
      },
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      runningMode: "VIDEO",
    });

    this.isInitialized = true;
    return true;
  }

  matrixMultiply(a, b) {
    const rows = a.length;
    const cols = b[0].length;
    const result = Array(rows)
      .fill()
      .map(() => Array(cols).fill(0));

    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        for (let k = 0; k < a[0].length; k++) {
          result[i][j] += a[i][k] * b[k][j];
        }
      }
    }

    return result;
  }

  estimateHeadPose(face2d) {
    const objectPointsArray = this.generic3dFaceCoordinates[0].map((_, i) => [
      this.generic3dFaceCoordinates[0][i],
      this.generic3dFaceCoordinates[1][i],
      this.generic3dFaceCoordinates[2][i],
    ]);

    const objMat = cv.matFromArray(6, 1, cv.CV_32FC3, objectPointsArray.flat());
    const imgMat = cv.matFromArray(6, 1, cv.CV_32FC2, face2d.flat());
    const camMat = cv.matFromArray(3, 3, cv.CV_32FC1, this.cameraMatrix.flat());
    const distMat = cv.matFromArray(1, 5, cv.CV_32FC1, this.cameraDistortion);
    const rvec = new cv.Mat(3, 1, cv.CV_32FC1);
    const tvec = new cv.Mat(3, 1, cv.CV_32FC1);

    cv.solvePnP(objMat, imgMat, camMat, distMat, rvec, tvec, false, cv.SOLVEPNP_EPNP);
    cv.solvePnP(objMat, imgMat, camMat, distMat, rvec, tvec, true, cv.SOLVEPNP_ITERATIVE);

    const rotVec = [rvec.data32F[0], rvec.data32F[1], rvec.data32F[2]];
    const transVec = [tvec.data32F[0], tvec.data32F[1], tvec.data32F[2]];

    objMat.delete();
    imgMat.delete();
    camMat.delete();
    distMat.delete();
    rvec.delete();
    tvec.delete();

    return { rotVec, transVec };
  }

  rodrigues(rotVec) {
    const rvecMat = cv.matFromArray(3, 1, cv.CV_32FC1, rotVec);
    const rotMat = new cv.Mat();
    cv.Rodrigues(rvecMat, rotMat);

    const R = [
      [rotMat.data32F[0], rotMat.data32F[1], rotMat.data32F[2]],
      [rotMat.data32F[3], rotMat.data32F[4], rotMat.data32F[5]],
      [rotMat.data32F[6], rotMat.data32F[7], rotMat.data32F[8]],
    ];

    rvecMat.delete();
    rotMat.delete();

    return R;
  }

  retrieveEyes(rotVec, transVec) {
    const headRotation = this.rodrigues(rotVec);
    const headTranslation = [[transVec[0]], [transVec[1]], [transVec[2]]];

    const faceLandmarks3d = this.matrixMultiply(headRotation, this.generic3dFaceCoordinates);

    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < faceLandmarks3d[i].length; j++) {
        faceLandmarks3d[i][j] += headTranslation[i][0];
      }
    }

    const rightEye = [
      0.5 * (faceLandmarks3d[0][0] + faceLandmarks3d[0][1]),
      0.5 * (faceLandmarks3d[1][0] + faceLandmarks3d[1][1]),
      0.5 * (faceLandmarks3d[2][0] + faceLandmarks3d[2][1]),
    ];

    const leftEye = [
      0.5 * (faceLandmarks3d[0][2] + faceLandmarks3d[0][3]),
      0.5 * (faceLandmarks3d[1][2] + faceLandmarks3d[1][3]),
      0.5 * (faceLandmarks3d[2][2] + faceLandmarks3d[2][3]),
    ];

    return { eyes: [rightEye, leftEye], headRotation };
  }

  normalizeEye(eye, headRotation, grayFrameMat) {
    const distance = Math.sqrt(eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]);
    const zScale = this.distanceNorm / distance;

    const scalingMatrix = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, zScale],
    ];

    const forward = eye.map((coord) => coord / distance);

    const down = [
      forward[1] * headRotation[2][0] - forward[2] * headRotation[1][0],
      forward[2] * headRotation[0][0] - forward[0] * headRotation[2][0],
      forward[0] * headRotation[1][0] - forward[1] * headRotation[0][0],
    ];
    const downNorm = Math.sqrt(down.reduce((sum, val) => sum + val * val, 0));
    for (let i = 0; i < down.length; i++) {
      down[i] /= downNorm;
    }

    const right = [
      down[1] * forward[2] - down[2] * forward[1],
      down[2] * forward[0] - down[0] * forward[2],
      down[0] * forward[1] - down[1] * forward[0],
    ];
    const rightNorm = Math.sqrt(right.reduce((sum, val) => sum + val * val, 0));
    for (let i = 0; i < right.length; i++) {
      right[i] /= rightNorm;
    }

    const rotationMatrix = [right, down, forward];

    const temp1 = this.matrixMultiply(rotationMatrix, this.cameraInverse);
    const temp2 = this.matrixMultiply(scalingMatrix, temp1);
    const transformationMatrix = this.matrixMultiply(this.cameraNorm, temp2);

    const transformData = this.transformMat.data64F;
    let idx = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        transformData[idx++] = transformationMatrix[i][j];
      }
    }

    const dsize = new cv.Size(this.eyeRoiSize[0], this.eyeRoiSize[1]);
    cv.warpPerspective(grayFrameMat, this.eyeWarpedMat, this.transformMat, dsize, cv.INTER_LINEAR);
    cv.equalizeHist(this.eyeWarpedMat, this.eyeWarpedMat);

    const eyeData = new Uint8Array(this.eyeWarpedMat.data.length);
    eyeData.set(this.eyeWarpedMat.data);
    return eyeData;
  }

  getFaceLandmarks(canvas) {
    if (!this.isInitialized || !this.faceLandmarker) {
      throw new Error("MediaPipe not initialized");
    }

    const results = this.faceLandmarker.detectForVideo(canvas, performance.now());

    if (!results.faceLandmarks || results.faceLandmarks.length === 0) {
      throw new Error("No face landmarks detected");
    }

    const landmarks = results.faceLandmarks[0];
    const width = canvas.width;
    const height = canvas.height;

    return landmarks.map((landmark) => [landmark.x * width, landmark.y * height]);
  }

  normalizeFrame(imageData, width, height) {
    this.ensureFrameResources(width, height);

    this.frameRgbaMat.data.set(imageData.data);
    cv.cvtColor(this.frameRgbaMat, this.frameRgbMat, cv.COLOR_RGBA2RGB);
    this.frameRgbaMat.copyTo(this.undistortedMat);
    // cv.undistort(this.frameRgbMat, this.undistortedMat, this.cameraMatrixMat, this.cameraDistortionMat);
    cv.cvtColor(this.undistortedMat, this.grayFrameMat, cv.COLOR_RGB2GRAY);
    cv.imshow(this.undistortedCanvas, this.undistortedMat);

    const landmarks = this.getFaceLandmarks(this.undistortedCanvas);

    const face2d = [
      landmarks[33],
      landmarks[133],
      landmarks[362],
      landmarks[263],
      landmarks[61],
      landmarks[291],
    ];

    const { rotVec, transVec } = this.estimateHeadPose(face2d);
    const { eyes, headRotation } = this.retrieveEyes(rotVec, transVec);

    const rightEye = this.normalizeEye(eyes[0], headRotation, this.grayFrameMat);
    const leftEye = this.normalizeEye(eyes[1], headRotation, this.grayFrameMat);

    return {
      rightEye: { data: rightEye, width: this.eyeRoiSize[0], height: this.eyeRoiSize[1] },
      leftEye: { data: leftEye, width: this.eyeRoiSize[0], height: this.eyeRoiSize[1] },
    };
  }
}

class RageNetPredictor {
  constructor() {
    this.session = null;
    this.isInitialized = false;
    this.inputNames = null;
    this.outputName = null;
    this.rightEyeBuffer = new Float32Array(EYE_ROI_SIZE[0] * EYE_ROI_SIZE[1]);
    this.leftEyeBuffer = new Float32Array(EYE_ROI_SIZE[0] * EYE_ROI_SIZE[1]);
    this.rightEyeTensor = new ort.Tensor("float32", this.rightEyeBuffer, [1, EYE_ROI_SIZE[1], EYE_ROI_SIZE[0], 1]);
    this.leftEyeTensor = new ort.Tensor("float32", this.leftEyeBuffer, [1, EYE_ROI_SIZE[1], EYE_ROI_SIZE[0], 1]);
  }

  async initialize() {
    if (!ort) {
      throw new Error("ONNX runtime module not loaded.");
    }

    this.session = await ort.InferenceSession.create("/rn_sw_attention.onnx", {
      executionProviders: ["webgpu", "webgl", "wasm"],
    });

    this.inputNames = this.session.inputNames;
    this.outputName = this.session.outputNames[0];
    this.isInitialized = true;
    return true;
  }

  preprocessEye(eyeBytes, buffer) {
    for (let i = 0; i < eyeBytes.length; i++) {
      const val0to1 = eyeBytes[i] / 255.0;
      buffer[i] = (val0to1 - 128.0) / 128.0;
    }
  }

  async predict(rightEyeBytes, leftEyeBytes) {
    if (!this.isInitialized) {
      throw new Error("ONNX model not initialized");
    }

    this.preprocessEye(rightEyeBytes, this.rightEyeBuffer);
    this.preprocessEye(leftEyeBytes, this.leftEyeBuffer);

    const feeds = {
      [this.inputNames[0]]: this.rightEyeTensor,
      [this.inputNames[1]]: this.leftEyeTensor,
    };

    const results = await this.session.run(feeds);
    const prediction = results[this.outputName];

    return { x: prediction.data[0], y: prediction.data[1] };
  }
}

let processingCanvas = null;
let processingCtx = null;

function ensureProcessingSurface(width, height) {
  if (!processingCanvas) {
    processingCanvas = createCanvas(width, height);
    if (!processingCanvas) {
      throw new Error(
        "Canvas APIs are not available in this browser; eye tracking requires OffscreenCanvas support.",
      );
    }
  }

  if (processingCanvas.width !== width || processingCanvas.height !== height) {
    processingCanvas.width = width;
    processingCanvas.height = height;
    processingCtx = null;
  }

  if (!processingCtx) {
    processingCtx = processingCanvas.getContext("2d", { willReadFrequently: true });
  }

  if (!processingCtx) {
    throw new Error("Unable to obtain a 2D canvas context required for frame processing.");
  }

  return processingCtx;
}

const state = {
  normalizer: null,
  predictor: null,
  ready: false,
  lastInference: 0,
  busy: false,
};

async function handleInit() {
  try {
    if (!state.normalizer) {
      state.normalizer = new MixedNormalizer();
    }

    if (!state.predictor) {
      state.predictor = new RageNetPredictor();
    }

    await state.normalizer.initialize();
    await state.predictor.initialize();
    ensureProcessingSurface(1, 1);

    state.ready = true;
    self.postMessage({ type: "ready" });
  } catch (error) {
    self.postMessage({
      type: "error",
      message: `Initialization failed: ${error.message}`,
      stack: error?.stack,
    });
  }
}

async function handleProcessFrame(data) {
  if (!state.ready || !state.normalizer || !state.predictor) {
    if (data.imageBitmap) {
      data.imageBitmap.close();
    }
    self.postMessage({ type: "skipped", reason: "not_ready" });
    return;
  }

  const now = performance.now();

  if (state.busy) {
    if (data.imageBitmap) {
      data.imageBitmap.close();
    }
    self.postMessage({ type: "skipped", reason: "busy" });
    return;
  }

  // if (now - state.lastInference < MIN_INFERENCE_INTERVAL) {
  //   if (data.imageBitmap) {
  //     data.imageBitmap.close();
  //   }
  //   self.postMessage({ type: "skipped", reason: "throttled" });
  //   return;
  // }

  // state.lastInference = performance.now();
  state.busy = true;

  let width = 0;
  let height = 0;
  let imageBitmap = null;

  try {
    ({ width, height, imageBitmap } = data);
    const ctx = ensureProcessingSurface(width, height);
    ctx.drawImage(imageBitmap, 0, 0, width, height);
    imageBitmap.close();
    imageBitmap = null;

    const frameImageData = ctx.getImageData(0, 0, width, height);
    const normalized = state.normalizer.normalizeFrame(frameImageData, width, height);
    const prediction = await state.predictor.predict(normalized.rightEye.data, normalized.leftEye.data);

    self.postMessage(
      {
        type: "result",
        gaze: prediction,
        rightEye: {
          width: normalized.rightEye.width,
          height: normalized.rightEye.height,
          buffer: normalized.rightEye.data.buffer,
        },
        leftEye: {
          width: normalized.leftEye.width,
          height: normalized.leftEye.height,
          buffer: normalized.leftEye.data.buffer,
        },
        timing: {
          startedAt: now,
          completedAt: state.lastInference,
        },
      },
      [normalized.rightEye.data.buffer, normalized.leftEye.data.buffer],
    );
  } catch (error) {
    if (imageBitmap) {
      try {
        imageBitmap.close();
      } catch (_) {
        // ignore double close
      }
    }
    self.postMessage({
      type: "error",
      message: `Processing failed: ${error.message}`,
      stack: error?.stack,
    });
  } finally {
    state.busy = false;
  }
}

self.onmessage = async (event) => {
  const { data } = event;

  switch (data.type) {
    case "init":
      await handleInit();
      break;
    case "process":
      await handleProcessFrame(data);
      break;
    case "reset":
      state.lastInference = 0;
      break;
    default:
      self.postMessage({ type: "error", message: `Unknown message type: ${data.type}` });
      break;
  }
};
