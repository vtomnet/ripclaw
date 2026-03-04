// import * as ort from "onnxruntime-web/webgpu";

// const EYE_WIDTH = 36;
// const EYE_HEIGHT = 60;
// const RUN_COUNT = 1; //15;
// const MODEL_URL = "/rn_sw_attention.onnx";

// const STATIC_EYE_BYTES_BASE64 = `
// AAcOFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71AwoRGB8mLTQ7QklQV15lbHN6gYiPlp2k
// q7K5wMfO1dzj6vH4Bg0UGyIpMDc+RUxTWmFob3Z9hIuSmaCnrrW8w8rR2N/m7fT7CRAXHiUsMzpBSE9W
// XWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+DBMaISgvNj1ES1JZYGdudXyDipGYn6attLvCydDX3uXs8/oB
// DxYdJCsyOUBHTlVcY2pxeH+GjZSboqmwt77FzNPa4ejv9v0EEhkgJy41PENKUVhfZm10e4KJkJeepayz
// usHIz9bd5Ovy+QAHFRwjKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKGB8mLTQ7QklQV15l
// bHN6gYiPlp2kq7K5wMfO1dzj6vH4/wYNGyIpMDc+RUxTWmFob3Z9hIuSmaCnrrW8w8rR2N/m7fT7AgkQ
// HiUsMzpBSE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTISgvNj1ES1JZYGdudXyDipGYn6attLvC
// ydDX3uXs8/oBCA8WJCsyOUBHTlVcY2pxeH+GjZSboqmwt77FzNPa4ejv9v0ECxIZJy41PENKUVhfZm10
// e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcKjE4P0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgf
// LTQ7QklQV15lbHN6gYiPlp2kq7K5wMfO1dzj6vH4/wYNFBsiMDc+RUxTWmFob3Z9hIuSmaCnrrW8w8rR
// 2N/m7fT7AgkQFx4lMzpBSE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoNj1ES1JZYGdudXyD
// ipGYn6attLvCydDX3uXs8/oBCA8WHSQrOUBHTlVcY2pxeH+GjZSboqmwt77FzNPa4ejv9v0ECxIZICcu
// PENKUVhfZm10e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcIyoxP0ZNVFtiaXB3foWMk5qhqK+2vcTL0tng
// 5+71/AMKERgfJi00QklQV15lbHN6gYiPlp2kq7K5wMfO1dzj6vH4/wYNFBsiKTA3RUxTWmFob3Z9hIuS
// maCnrrW8w8rR2N/m7fT7AgkQFx4lLDM6SE9WXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9
// S1JZYGdudXyDipGYn6attLvCydDX3uXs8/oBCA8WHSQrMjlATlVcY2pxeH+GjZSboqmwt77FzNPa4ejv
// 9v0ECxIZICcuNTxDUVhfZm10e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcIyoxOD9GVFtiaXB3foWMk5qh
// qK+2vcTL0tng5+71/AMKERgfJi00O0JJV15lbHN6gYiPlp2kq7K5wMfO1dzj6vH4/wYNFBsiKTA3PkVM
// WmFob3Z9hIuSmaCnrrW8w8rR2N/m7fT7AgkQFx4lLDM6QUhPXWRrcnmAh46VnKOqsbi/xs3U2+Lp8Pf+
// BQwTGiEoLzY9REtSYGdudXyDipGYn6attLvCydDX3uXs8/oBCA8WHSQrMjlAR05VY2pxeH+GjZSboqmw
// t77FzNPa4ejv9v0ECxIZICcuNTxDSlFYZm10e4KJkJeepayzusHIz9bd5Ovy+QAHDhUcIyoxOD9GTVRb
// aXB3foWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdebHN6gYiPlp2kq7K5wMfO1dzj6vH4/wYN
// FBsiKTA3PkVMU1phb3Z9hIuSmaCnrrW8w8rR2N/m7fT7AgkQFx4lLDM6QUhPVl1kcnmAh46VnKOqsbi/
// xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBndXyDipGYn6attLvCydDX3uXs8/oBCA8WHSQrMjlAR05VXGNq
// eH+GjZSboqmwt77FzNPa4ejv9v0ECxIZICcuNTxDSlFYX2Zte4KJkJeepayzusHIz9bd5Ovy+QAHDhUc
// IyoxOD9GTVRbYmlwfoWMk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzgYiPlp2kq7K5wMfO
// 1dzj6vH4/wYNFBsiKTA3PkVMU1phaG92hIuSmaCnrrW8w8rR2N/m7fT7AgkQFx4lLDM6QUhPVl1ka3J5
// h46VnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8ipGYn6attLvCydDX3uXs8/oBCA8WHSQr
// MjlAR05VXGNqcXh/jZSboqmwt77FzNPa4ejv9v0ECxIZICcuNTxDSlFYX2ZtdHuCkJeepayzusHIz9bd
// 5Ovy+QAHDhUcIyoxOD9GTVRbYmlwd36Fk5qhqK+2vcTL0tng5+71/AMKERgfJi00O0JJUFdeZWxzeoGI
// lp2kq7K5wMfO1dzj6vH4/wYNFBsiKTA3PkVMU1phaG92fYSLmaCnrrW8w8rR2N/m7fT7AgkQFx4lLDM6
// QUhPVl1ka3J5gIeOnKOqsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8g4qRn6attLvCydDX3uXs
// 8/oBCA8WHSQrMjlAR05VXGNqcXh/ho2Uoqmwt77FzNPa4ejv9v0ECxIZICcuNTxDSlFYX2ZtdHuCiZCX
// payzusHIz9bd5Ovy+QAHDhUcIyoxOD9GTVRbYmlwd36FjJOaqK+2vcTL0tng5+71/AMKERgfJi00O0JJ
// UFdeZWxzeoGIj5adq7K5wMfO1dzj6vH4/wYNFBsiKTA3PkVMU1phaG92fYSLkpmgrrW8w8rR2N/m7fT7
// AgkQFx4lLDM6QUhPVl1ka3J5gIeOlZyjsbi/xs3U2+Lp8Pf+BQwTGiEoLzY9REtSWWBnbnV8g4qRmJ+m
// `;

// const origLog = console.log;
// const origWarn = console.warn;
// const origError = console.error;
// const buffer = [];

// function flush() {
//   if (!buffer.length) return;
//   fetch("http://localhost:3000/log", {
//     method: "POST",
//     headers: { "Content-Type": "application/json" },
//     body: JSON.stringify({ logs: buffer.splice(0) }),
//   });
// }

// console.log = (...args) => {
//   const message = args.join(" ");
//   buffer.push({ time: Date.now(), level: "log", message });
//   origLog(...args);
//   if (buffer.length >= 10) flush();
// };

// console.warn = (...args) => {
//   const message = args.join(" ");
//   buffer.push({ time: Date.now(), level: "warn", message });
//   origWarn(...args);
//   if (buffer.length >= 10) flush();
// };

// console.error = (...args) => {
//   const message = args.join(" ");
//   buffer.push({ time: Date.now(), level: "error", message });
//   origError(...args);
//   if (buffer.length >= 10) flush();
// };

// setInterval(flush, 2000); // flush every 2s

// const startTimestamp = performance.now();
// const logContainer = document.getElementById("log");

// function sanitizeBase64(base64: string): string {
//   return base64.replace(/\s+/g, "");
// }

// function decodeStaticEye(): Uint8Array | never {
//   const sanitized = sanitizeBase64(STATIC_EYE_BYTES_BASE64);
//   const binary = atob(sanitized);
//   const bytes = new Uint8Array(binary.length);
//   for (let i = 0; i < binary.length; i += 1) {
//     bytes[i] = binary.charCodeAt(i);
//   }
//   return bytes;
// }

// function preprocessEye(eyeBytes: Uint8Array, output: Float32Array): void {
//   for (let i = 0; i < eyeBytes.length; i += 1) {
//     const val0to1 = eyeBytes[i] / 255;
//     output[i] = (val0to1 - 128.0) / 128.0;
//   }
// }

// function serializeDetails(details: unknown): string {
//   return JSON.stringify(
//     details,
//     (_key, value) => {
//       if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
//         return Array.from(value as Iterable<number>);
//       }
//       return value;
//     },
//     2,
//   );
// }

// function log(message: string, details?: unknown): void {
//   const now = performance.now();
//   const delta = now - startTimestamp;
//   if (details !== undefined) {
//     console.log(`[${delta.toFixed(2)}ms] ${message}`, details);
//   } else {
//     console.log(`[${delta.toFixed(2)}ms] ${message}`);
//   }

//   const container = logContainer;
//   if (!container) {
//     return;
//   }

//   const entry = document.createElement("div");
//   entry.className = "log-entry";

//   const timeEl = document.createElement("time");
//   timeEl.textContent = `${delta.toFixed(2)} ms`;
//   entry.appendChild(timeEl);

//   const summary = document.createElement("div");
//   summary.textContent = message;
//   entry.appendChild(summary);

//   if (details !== undefined) {
//     const pre = document.createElement("pre");
//     pre.textContent = serializeDetails(details);
//     entry.appendChild(pre);
//   }

//   container.appendChild(entry);
// }

// async function runTest(): Promise<void> {
//   log("Bootstrapping test harness", {
//     href: window.location.href,
//     userAgent: navigator.userAgent,
//     hardwareConcurrency: navigator.hardwareConcurrency ?? null,
//     webgpu: Boolean(navigator.gpu),
//   });

//   // ort.env.trace = true;
//   ort.env.debug = true;
//   ort.env.logLevel = "verbose";

//   if (ort.env.wasm) {
//     // ort.env.wasm.numThreads = Math.min(4, Math.max(2, Math.ceil((navigator.hardwareConcurrency ?? 2) / 2)));
//     log("Configured onnxruntime-web environment", {
//       wasmThreads: ort.env.wasm.numThreads,
//       wasmProxy: ort.env.wasm.proxy,
//     });
//   }
//   // if (ort.env.webgpu) {
//   //   ort.env.webgpu.profiling = {
//   //     mode: "default",
//   //     ondata: (data) => {
//   //       log("WebGPU profiling", {
//   //         data,
//   //       });
//   //     }
//   //   }
//   // }

//   const staticEyeBytes = decodeStaticEye();
//   log("Loaded static eye patch payload", { byteLength: staticEyeBytes.byteLength });

//   const rightEyeBuffer = new Float32Array(EYE_WIDTH * EYE_HEIGHT);
//   const leftEyeBuffer = new Float32Array(EYE_WIDTH * EYE_HEIGHT);

//   preprocessEye(staticEyeBytes, rightEyeBuffer);
//   preprocessEye(staticEyeBytes, leftEyeBuffer);
//   log("Populated normalized input buffers", { sample: Array.from(rightEyeBuffer.slice(0, 6)) });

//   const rightEyeTensor = new ort.Tensor("float32", rightEyeBuffer, [1, EYE_HEIGHT, EYE_WIDTH, 1]);
//   const leftEyeTensor = new ort.Tensor("float32", leftEyeBuffer, [1, EYE_HEIGHT, EYE_WIDTH, 1]);

//   log("Creating InferenceSession", { modelPath: MODEL_URL });
//   performance.mark("session:create:start");
//   const session = await ort.InferenceSession.create(MODEL_URL, {
//     executionProviders: ["webgpu"],
//     // enableProfiling: true,
//   });
//   performance.mark("session:create:end");
//   performance.measure("session:create", "session:create:start", "session:create:end");

//   log("InferenceSession ready", {
//     inputNames: session.inputNames,
//     outputNames: session.outputNames,
//   });

//   const feeds: Record<string, ort.Tensor> = {
//     [session.inputNames[0]]: rightEyeTensor,
//     [session.inputNames[1]]: leftEyeTensor,
//   };

//   performance.mark("session:warmup:start");
//   const warmupStart = performance.now();
//   const warmupOutput = await session.run(feeds);
//   const warmupDuration = performance.now() - warmupStart;
//   performance.mark("session:warmup:end");
//   performance.measure("session:warmup", "session:warmup:start", "session:warmup:end");
//   const warmupGaze = warmupOutput[session.outputNames[0]].data.slice(0, 2);
//   log("Warmup run complete", {
//     warmupMs: warmupDuration.toFixed(2),
//     gaze: Array.from(warmupGaze),
//   });

//   const timings: number[] = [];
//   for (let i = 0; i < RUN_COUNT; i += 1) {
//     performance.mark(`session:run:${i}:start`);
//     const iterationStart = performance.now();
//     const output = await session.run(feeds);
//     const iterationDuration = performance.now() - iterationStart;
//     performance.mark(`session:run:${i}:end`);
//     performance.measure(`session:run:${i}`, `session:run:${i}:start`, `session:run:${i}:end`);
//     timings.push(iterationDuration);

//     const gaze = output[session.outputNames[0]].data.slice(0, 2);
//     log(`Iteration ${i + 1}/${RUN_COUNT}`, {
//       durationMs: iterationDuration.toFixed(2),
//       gaze: Array.from(gaze),
//     });
//   }

//   const average = timings.reduce((sum, val) => sum + val, 0) / timings.length;
//   const min = Math.min(...timings);
//   const max = Math.max(...timings);

//   log("Inference timing summary", {
//     runCount: RUN_COUNT,
//     warmupMs: warmupDuration.toFixed(2),
//     averageMs: average.toFixed(2),
//     minMs: min.toFixed(2),
//     maxMs: max.toFixed(2),
//   });

//   const measures = performance.getEntriesByType("measure");
//   if (measures.length > 0) {
//     log(
//       "Performance measures",
//       measures.map((entry) => ({ name: entry.name, duration: entry.duration })),
//     );
//   }

//   // session.endProfiling();
// }

// document.getElementById("startBtn")?.addEventListener("click", (_) => {
//   runTest()
//     .catch((error: Error) => {
//       console.error("Performance harness failed:", error);
//       log("Performance harness failed", { message: error.message, stack: error.stack });
//     });
// });

import * as ort from "onnxruntime-web/webgpu";

const EYE_WIDTH = 36;
const EYE_HEIGHT = 60;
const RUN_COUNT = 15;
const MODEL_URL = "http://localhost:3001/rn_sw_attention.onnx";

const STATIC_EYE_BYTES_BASE64 = `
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
`;

const origLog = console.log;
const origWarn = console.warn;
const origError = console.error;
const buffer = [];

function flush() {
  if (!buffer.length) return;
  fetch("http://localhost:3002/log", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ logs: buffer.splice(0) }),
  });
}

console.log = (...args) => {
  const message = args.join(" ");
  buffer.push({ time: Date.now(), level: "log", message });
  origLog(...args);
  if (buffer.length >= 10) flush();
};

console.warn = (...args) => {
  const message = args.join(" ");
  buffer.push({ time: Date.now(), level: "warn", message });
  origWarn(...args);
  if (buffer.length >= 10) flush();
};

console.error = (...args) => {
  const message = args.join(" ");
  buffer.push({ time: Date.now(), level: "error", message });
  origError(...args);
  if (buffer.length >= 10) flush();
};

setInterval(flush, 2000); // flush every 2s

const startTimestamp = performance.now();
const logContainer = document.getElementById("log");

function sanitizeBase64(base64: string): string {
  return base64.replace(/\s+/g, "");
}

function decodeStaticEye(): Uint8Array | never {
  const sanitized = sanitizeBase64(STATIC_EYE_BYTES_BASE64);
  const binary = atob(sanitized);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function preprocessEye(eyeBytes: Uint8Array, output: Float32Array): void {
  for (let i = 0; i < eyeBytes.length; i += 1) {
    const val0to1 = eyeBytes[i] / 255;
    output[i] = (val0to1 - 128.0) / 128.0;
  }
}

function serializeDetails(details: unknown): string {
  return JSON.stringify(
    details,
    (_key, value) => {
      if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
        return Array.from(value as Iterable<number>);
      }
      return value;
    },
    2,
  );
}

function log(message: string, details?: unknown): void {
  const now = performance.now();
  const delta = now - startTimestamp;
  if (details !== undefined) {
    console.log(`[${delta.toFixed(2)}ms] ${message}`, details);
  } else {
    console.log(`[${delta.toFixed(2)}ms] ${message}`);
  }

  const container = logContainer;
  if (!container) {
    return;
  }

  const entry = document.createElement("div");
  entry.className = "log-entry";

  const timeEl = document.createElement("time");
  timeEl.textContent = `${delta.toFixed(2)} ms`;
  entry.appendChild(timeEl);

  const summary = document.createElement("div");
  summary.textContent = message;
  entry.appendChild(summary);

  if (details !== undefined) {
    const pre = document.createElement("pre");
    pre.textContent = serializeDetails(details);
    entry.appendChild(pre);
  }

  container.appendChild(entry);
}

async function runTest(): Promise<void> {
  log("Bootstrapping test harness", {
    href: window.location.href,
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency ?? null,
    webgpu: Boolean(navigator.gpu),
  });

  // ort.env.trace = true;
  // ort.env.debug = true;
  // ort.env.logLevel = "verbose";

  if (ort.env.wasm) {
    ort.env.wasm.wasmPaths = "http://localhost:3001/ort/";
    // ort.env.wasm.numThreads = Math.min(4, Math.max(2, Math.ceil((navigator.hardwareConcurrency ?? 2) / 2)));
    log("Configured onnxruntime-web environment", {
      wasmThreads: ort.env.wasm.numThreads,
      wasmProxy: ort.env.wasm.proxy,
    });
  }
  // if (ort.env.webgpu) {
    ort.env.webgpu.profiling = {
      mode: "default",
    };
    // Set power preference for better GPU selection
    // ort.env.webgpu.powerPreference = 'high-performance';
  // }

  const staticEyeBytes = decodeStaticEye();
  log("Loaded static eye patch payload", { byteLength: staticEyeBytes.byteLength });

  const rightEyeBuffer = new Float32Array(EYE_WIDTH * EYE_HEIGHT);
  const leftEyeBuffer = new Float32Array(EYE_WIDTH * EYE_HEIGHT);

  preprocessEye(staticEyeBytes, rightEyeBuffer);
  preprocessEye(staticEyeBytes, leftEyeBuffer);
  log("Populated normalized input buffers", { sample: Array.from(rightEyeBuffer.slice(0, 6)) });

  log("Creating InferenceSession", { modelPath: MODEL_URL });
  performance.mark("session:create:start");
  const session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ["webgpu", "wasm"],
    enableGraphCapture: true,
    preferredOutputLocation: 'gpu-buffer',
    enableProfiling: true,
  });
  performance.mark("session:create:end");
  performance.measure("session:create", "session:create:start", "session:create:end");

  log("InferenceSession ready", {
    inputNames: session.inputNames,
    outputNames: session.outputNames,
  });

  // Get WebGPU device for creating buffers
  const device = ort.env.webgpu.device;
  if (!device) {
    throw new Error("WebGPU device not available");
  }

  // Upload inputs to GPU buffers once
  const inputBufferSize = EYE_WIDTH * EYE_HEIGHT * 4; // bytes for float32
  const alignedSize = Math.ceil(inputBufferSize / 16) * 16;

  const rightGpuBuffer = device.createBuffer({
    size: alignedSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(rightGpuBuffer, 0, rightEyeBuffer);

  const leftGpuBuffer = device.createBuffer({
    size: alignedSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(leftGpuBuffer, 0, leftEyeBuffer);

  const rightEyeTensor = ort.Tensor.fromGpuBuffer(rightGpuBuffer, {
    dataType: "float32",
    dims: [1, EYE_HEIGHT, EYE_WIDTH, 1],
  });
  const leftEyeTensor = ort.Tensor.fromGpuBuffer(leftGpuBuffer, {
    dataType: "float32",
    dims: [1, EYE_HEIGHT, EYE_WIDTH, 1],
  });

  const feeds: Record<string, ort.Tensor> = {
    [session.inputNames[0]]: rightEyeTensor,
    [session.inputNames[1]]: leftEyeTensor,
  };

  performance.mark("session:warmup:start");
  const warmupStart = performance.now();
  const warmupOutput = await session.run(feeds, {
    logSeverityLevel: 0,
    logVerbosityLevel: 0,
  });
  const warmupGazeTensor = warmupOutput[session.outputNames[0]];
  const warmupGazeData = await warmupGazeTensor.getData();
  const warmupGaze = warmupGazeData.slice(0, 2);
  const warmupDuration = performance.now() - warmupStart;
  performance.mark("session:warmup:end");
  performance.measure("session:warmup", "session:warmup:start", "session:warmup:end");
  log("Warmup run complete", {
    warmupMs: warmupDuration.toFixed(2),
    gaze: Array.from(warmupGaze),
  });

  const timings: number[] = [];
  for (let i = 0; i < RUN_COUNT; i += 1) {
    performance.mark(`session:run:${i}:start`);
    const iterationStart = performance.now();
    const output = await session.run(feeds);
    const gazeTensor = output[session.outputNames[0]];
    const gazeData = await gazeTensor.getData();
    const iterationDuration = performance.now() - iterationStart;
    performance.mark(`session:run:${i}:end`);
    performance.measure(`session:run:${i}`, `session:run:${i}:start`, `session:run:${i}:end`);
    timings.push(iterationDuration);

    const gaze = gazeData.slice(0, 2);
    log(`Iteration ${i + 1}/${RUN_COUNT}`, {
      durationMs: iterationDuration.toFixed(2),
      gaze: Array.from(gaze),
    });
  }

  const average = timings.reduce((sum, val) => sum + val, 0) / timings.length;
  const min = Math.min(...timings);
  const max = Math.max(...timings);

  log("Inference timing summary", {
    runCount: RUN_COUNT,
    warmupMs: warmupDuration.toFixed(2),
    averageMs: average.toFixed(2),
    minMs: min.toFixed(2),
    maxMs: max.toFixed(2),
  });

  const measures = performance.getEntriesByType("measure");
  if (measures.length > 0) {
    log(
      "Performance measures",
      measures.map((entry) => ({ name: entry.name, duration: entry.duration })),
    );
  }

  // Clean up GPU buffers (user-managed)
  rightGpuBuffer.destroy();
  leftGpuBuffer.destroy();

  // session.endProfiling(); // Commented out as profiling is disabled
}

document.getElementById("startBtn")?.addEventListener("click", (_) => {
  runTest()
    .catch((error: Error) => {
      console.error("Performance harness failed:", error);
      log("Performance harness failed", { message: error.message, stack: error.stack });
    });
});
