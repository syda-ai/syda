import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { proxyToBackend } from '../app/lib/backend-proxy.ts';

async function withBackend(handler, run) {
  const server = http.createServer(handler);
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  try { await run(`http://127.0.0.1:${server.address().port}`); } finally { server.close(); }
}

test('forwards method, path, query, headers and body, and returns status, cookies and body', async () => {
  await withBackend((req, res) => {
    let body = '';
    req.on('data', (chunk) => { body += chunk; });
    req.on('end', () => {
      res.setHeader('Set-Cookie', ['a=1; Path=/', 'b=2; Path=/']);
      res.writeHead(201, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ method: req.method, url: req.url, cookie: req.headers.cookie, host: req.headers.host, body }));
    });
  }, async (backend) => {
    const response = await proxyToBackend(new Request('http://studio.example/api/things?x=1', {
      method: 'POST', headers: { cookie: 'session=abc', 'content-type': 'application/json' }, body: '{"name":"n"}',
    }), backend);
    assert.equal(response.status, 201);
    assert.deepEqual(response.headers.getSetCookie(), ['a=1; Path=/', 'b=2; Path=/']);
    const echoed = await response.json();
    assert.equal(echoed.method, 'POST');
    assert.equal(echoed.url, '/api/things?x=1');
    assert.equal(echoed.cookie, 'session=abc');
    assert.notEqual(echoed.host, 'studio.example');
    assert.equal(echoed.body, '{"name":"n"}');
  });
});

test('streams event streams without buffering and marks them uncompressed', async () => {
  let finish;
  await withBackend((req, res) => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    res.write(': keep-alive\n\n');
    finish = () => res.end('data: done\n\n');
  }, async (backend) => {
    const response = await proxyToBackend(new Request('http://studio.example/api/agent/chat', { method: 'POST', body: '{}' }), backend);
    assert.equal(response.headers.get('Cache-Control'), 'no-cache, no-transform');
    const reader = response.body.getReader();
    assert.equal(new TextDecoder().decode((await reader.read()).value), ': keep-alive\n\n');
    finish();
    assert.equal(new TextDecoder().decode((await reader.read()).value), 'data: done\n\n');
  });
});

test('a 204 answer has no body', async () => {
  await withBackend((req, res) => { res.writeHead(204); res.end(); }, async (backend) => {
    const response = await proxyToBackend(new Request('http://studio.example/api/auth/cookie/login', { method: 'POST', body: 'x' }), backend);
    assert.equal(response.status, 204);
    assert.equal(response.body, null);
  });
});

test('a read that hits an API connection being closed goes again once', async () => {
  let calls = 0;
  await withBackend((req, res) => {
    calls += 1;
    if (calls === 1) { req.socket.destroy(); return; }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('{"ok":true}');
  }, async (backend) => {
    const response = await proxyToBackend(new Request('http://studio.example/api/auth/registration'), backend);
    assert.equal(response.status, 200);
    assert.equal(calls, 2);
  });
});

test('a write that hits a closed connection is not sent twice', async () => {
  let calls = 0;
  await withBackend((req, res) => { calls += 1; req.socket.destroy(); }, async (backend) => {
    await assert.rejects(proxyToBackend(new Request('http://studio.example/api/things', { method: 'POST', body: '{}' }), backend));
    assert.equal(calls, 1);
  });
});
