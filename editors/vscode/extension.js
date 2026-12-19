const vscode = require("vscode");
const fs = require("fs");
const path = require("path");
const { LanguageClient } = require("vscode-languageclient/node");

let client;

async function activate(context) {
    const root = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    const config = vscode.workspace.getConfiguration("venom");
    const localPython = root && path.join(root, ".venv", "bin", "python");
    const python = config.get("pythonPath") || (localPython && fs.existsSync(localPython) ? localPython : "python3");
    const compiler = config.get("compilerPath") || (root && ["release", "debug"]
        .map(profile => path.join(root, "target", profile, "venomc")).find(file => fs.existsSync(file)));
    const env = { ...process.env };
    if (compiler) env.VENOMC = compiler;
    const server = { command: python, args: ["-m", "venom.lsp"], options: { env, cwd: root } };
    client = new LanguageClient("venom", "Venom", server, {
        documentSelector: [{ scheme: "file", language: "venom" }]
    });
    context.subscriptions.push({ dispose: () => { if (client) client.stop(); } });
    await client.start();
}

function deactivate() {
    return client?.stop();
}

module.exports = { activate, deactivate };
