// A port override never changes the local host or selects an external URL.
const port = Number(process.env.SADA_DEMO_WEB_PORT || 3000);
if (!Number.isInteger(port) || port < 1024 || port > 65535) throw Error("Invalid demo port");
module.exports = "http://127.0.0.1:" + port;
