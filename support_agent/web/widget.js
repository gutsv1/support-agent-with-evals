// Adds a chat bubble to any page:
//   <script src="http://127.0.0.1:8000/widget.js" data-customer-token="..." defer></script>
// The token is optional. Make it on your server for a signed-in customer (see support_agent/auth.py).
(() => {
  const script = document.currentScript;
  const token = script.dataset.customerToken;
  const frame = document.createElement("iframe");
  frame.src = new URL("/", script.src) + (token ? "#token=" + encodeURIComponent(token) : "");
  frame.title = "Support chat";
  frame.style.cssText = "position:fixed;right:20px;bottom:88px;width:min(380px,calc(100vw - 40px));" +
    "height:min(560px,calc(100vh - 120px));border:0;border-radius:14px;box-shadow:0 8px 40px #0003;z-index:99999;display:none";
  const button = document.createElement("button");
  button.textContent = "Help";
  button.setAttribute("aria-expanded", "false");
  button.style.cssText = "position:fixed;right:20px;bottom:20px;padding:14px 22px;border:0;border-radius:28px;" +
    "background:#0f5c4d;color:#fff;font:600 15px system-ui;cursor:pointer;z-index:99999;box-shadow:0 4px 16px #0003";
  button.onclick = () => {
    const open = frame.style.display === "none";
    frame.style.display = open ? "block" : "none";
    button.textContent = open ? "Close" : "Help";
    button.setAttribute("aria-expanded", String(open));
  };
  document.body.append(frame, button);
})();
