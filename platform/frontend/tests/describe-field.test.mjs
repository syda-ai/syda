import assert from 'node:assert/strict';
import test from 'node:test';
import { describeField } from '../app/lib/describe-field.ts';

test('fields read as plain words', () => {
  assert.equal(describeField('date'), 'date');
  assert.equal(describeField({ type: 'integer', constraints: { primary_key: true } }), 'integer · primary key');
  assert.equal(
    describeField({ type: 'foreign_key', references: { schema: 'uat_authors', field: 'id' }, not_null: true }),
    'foreign key → uat_authors.id · required',
  );
  assert.equal(describeField({ type: 'float', min: 0.01 }), 'float · at least 0.01');
  assert.equal(describeField({ type: 'integer', min: 1, max: 5 }), 'integer · 1 to 5');
  assert.equal(describeField({ type: 'text', enum: ['a', 'b'], unique: true }), 'text · unique · one of a, b');
});
