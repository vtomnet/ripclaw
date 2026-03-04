import express from "express";
import fs from "fs";

const app = express();
app.use(express.json());

// Enable CORS for all origins
app.use((req, res, next) => {
  res.header('Access-Control-Allow-Origin', '*');
  res.header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS');
  res.header('Access-Control-Allow-Headers', 'Origin, X-Requested-With, Content-Type, Accept, Authorization');

  // Handle preflight requests
  if (req.method === 'OPTIONS') {
    res.sendStatus(200);
  } else {
    next();
  }
});

app.post("/log", (req, res) => {
  const data = req.body.logs.map(
    l => `[${new Date(l.time).toISOString()}] ${l.level.toUpperCase()} ${l.message}`
  ).join("\n") + "\n";
  const timestamp = Math.floor(Date.now() / 1000);
  fs.appendFileSync(`browser_logs_${timestamp}.txt`, data);
  res.sendStatus(200);
});

app.listen(3002, () => console.log("Listening"));
