import puppeteer from "../code/web/node_modules/puppeteer-core/lib/esm/puppeteer/puppeteer-core.js";
import { readFile } from "node:fs/promises";
const browser = await puppeteer.launch({ executablePath: "/usr/bin/google-chrome" });
const page = await browser.newPage();
const css = await readFile("code/web/style.css", "utf-8"), html = await readFile("code/web/index.html", "utf-8");
const rows = [["Linear layer (served)", "Early blight, 100%"], ["SVM", "Late blight, 99%"], ["MLP", "Late blight, 99%"], ["Random forest", "Late blight, 67%"]]
  .map(([a, b]) => `<tr><th scope="row">${a}</th><td>${b}</td><td>98.3%</td><td>96.7%</td><td>56.3%</td></tr>`).join("");
await page.setContent(html.replace(/<meta http-equiv[^>]*>/, "").replace(/<link rel="stylesheet"[^>]*>/, `<style>${css}</style>`).replace(/<script[^>]*><\/script>/, "").replace("<tbody></tbody>", `<tbody>${rows}</tbody>`));
for (const width of [360, 390, 430]) {
  await page.setViewport({ width, height: 800 });
  console.log(width, JSON.stringify(await page.$eval(".wide", (n) => ({ table: n.scrollWidth, room: n.clientWidth, columns: [...n.querySelectorAll("thead th")].map((c) => Math.round(c.getBoundingClientRect().width)), font: getComputedStyle(n).fontFamily.slice(0, 30) }))));
}
await browser.close();
