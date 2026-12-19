import assert from 'node:assert/strict';
import test from 'node:test';
import { guardFraming } from '../app/lib/frame-guard.ts';

test('pages may only be framed by Studio itself', () => {
  const headers = guardFraming(new Headers());
  assert.equal(headers.get('X-Frame-Options'), 'SAMEORIGIN');
  assert.equal(headers.get('Content-Security-Policy'), "frame-ancestors 'self'");
});

test('an existing policy keeps its rules and gains frame-ancestors once', () => {
  const headers = guardFraming(new Headers({ 'Content-Security-Policy': 'sandbox' }));
  assert.equal(headers.get('Content-Security-Policy'), "sandbox; frame-ancestors 'self'");
  assert.equal(guardFraming(headers).get('Content-Security-Policy'), "sandbox; frame-ancestors 'self'");
  const own = guardFraming(new Headers({ 'Content-Security-Policy': "frame-ancestors 'none'" }));
  assert.equal(own.get('Content-Security-Policy'), "frame-ancestors 'none'");
});
