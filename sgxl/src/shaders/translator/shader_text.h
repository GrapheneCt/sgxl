#ifndef SGXL_SHADERS_TRANSLATOR_SHADER_TEXT_H
#define SGXL_SHADERS_TRANSLATOR_SHADER_TEXT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <new>

// Small, explicit string/container helpers for the shader-source front end.
//
// The GLSL preprocessor/translator are ports of VitaGL's std::string/std::list/
// std::map based code. The SDK target tree ships no C++ standard library headers, and
// REFERENCE.md forbids C++ runtime features that could bloat the module, so the port
// uses these minimal types instead. They are only exercised while a shader is being
// compiled (never per frame), so the simple malloc-backed implementations are fine.
//
// Semantics intentionally mirror the std:: subset used by the reference sources:
//   * String      owning byte string (std::string subset)
//   * Vector<T>   contiguous growable array (std::vector subset)
//   * List<T>     doubly linked list with stable iterators (std::list subset -
//                 iterator stability is required by the macro expansion algorithm)
//   * HashMap<T>  open addressing string -> T map (std::map subset, iteration order
//                 is never observed by the ported code)

namespace sgxl {
namespace shader {

inline uint32_t hsTextLength(const char *text)
{
	if (text == 0)
	{
		return 0;
	}
	uint32_t length = 0;
	while (text[length] != '\0')
	{
		length++;
	}
	return length;
}

inline void *hsAlloc(uint32_t size)
{
	if (size == 0)
	{
		size = 1;
	}
	return malloc(size);
}

inline void *hsRealloc(void *pointer, uint32_t size)
{
	if (size == 0)
	{
		size = 1;
	}
	return realloc(pointer, size);
}

inline void hsFree(void *pointer)
{
	if (pointer != 0)
	{
		free(pointer);
	}
}

inline uint32_t hsHash(const char *text, uint32_t length)
{
	uint32_t hash = 0x811C9DC5u;
	for (uint32_t i = 0; i < length; i++)
	{
		hash ^= (uint32_t)(uint8_t)text[i];
		hash *= 0x01000193u;
	}
	return hash;
}

// ---------------------------------------------------------------------------
// String
// ---------------------------------------------------------------------------

class String
{
public:

	String() :
		m_data(0),
		m_size(0),
		m_capacity(0)
	{
	}

	String(const char *text)
	{
		m_data = 0;
		m_size = 0;
		m_capacity = 0;
		assign(text, hsTextLength(text));
	}

	String(const char *text, uint32_t length)
	{
		m_data = 0;
		m_size = 0;
		m_capacity = 0;
		assign(text, length);
	}

	String(const String &other)
	{
		m_data = 0;
		m_size = 0;
		m_capacity = 0;
		assign(other.m_data, other.m_size);
	}

	~String()
	{
		hsFree(m_data);
		m_data = 0;
	}

	String &operator =(const String &other)
	{
		if (this != &other)
		{
			assign(other.m_data, other.m_size);
		}
		return *this;
	}

	String &operator =(const char *text)
	{
		assign(text, hsTextLength(text));
		return *this;
	}

	const char *c_str() const
	{
		return m_data != 0 ? m_data : "";
	}

	char *data()
	{
		return m_data;
	}

	const char *data() const
	{
		return m_data;
	}

	uint32_t size() const
	{
		return m_size;
	}

	uint32_t length() const
	{
		return m_size;
	}

	bool empty() const
	{
		return m_size == 0;
	}

	void clear()
	{
		m_size = 0;
		if (m_data != 0)
		{
			m_data[0] = '\0';
		}
	}

	void reset()
	{
		clear();
	}

	void reserve(uint32_t capacity)
	{
		if (capacity > m_capacity)
		{
			(void)grow(capacity);
		}
	}

	void shrinkToFit()
	{
		if (m_size + 1 >= m_capacity)
		{
			return;
		}
		char *data = (char *)hsAlloc(m_size + 1);
		if (data == 0)
		{
			return;
		}
		if (m_size != 0)
		{
			memcpy(data, m_data, m_size);
		}
		data[m_size] = '\0';
		hsFree(m_data);
		m_data = data;
		m_capacity = m_size + 1;
	}

	char &operator [](uint32_t index)
	{
		return m_data[index];
	}

	const char &operator [](uint32_t index) const
	{
		return m_data[index];
	}

	char &back()
	{
		return m_data[m_size - 1];
	}

	const char &back() const
	{
		return m_data[m_size - 1];
	}

	void assign(const char *text, uint32_t length)
	{
		if (length == 0 || text == 0)
		{
			clear();
			return;
		}
		if (!ensureCapacity(length + 1) || m_data == 0)
		{
			return; // allocation failure: leave the string unchanged (never write through null)
		}
		memmove(m_data, text, length);
		m_data[length] = '\0';
		m_size = length;
	}

	void append(const char *text, uint32_t length)
	{
		if (text == 0 || length == 0)
		{
			return;
		}
		if (!ensureCapacity(m_size + length + 1) || m_data == 0)
		{
			return; // allocation failure: drop the append instead of writing through null
		}
		memmove(m_data + m_size, text, length);
		m_size += length;
		m_data[m_size] = '\0';
	}

	void append(const String &text)
	{
		append(text.m_data, text.m_size);
	}

	void append(const char *text)
	{
		append(text, hsTextLength(text));
	}

	void append(char value)
	{
		if (!ensureCapacity(m_size + 2) || m_data == 0)
		{
			return; // allocation failure: drop the append
		}
		m_data[m_size] = value;
		m_size++;
		m_data[m_size] = '\0';
	}

	String &operator +=(const String &text)
	{
		append(text);
		return *this;
	}

	String &operator +=(const char *text)
	{
		append(text);
		return *this;
	}

	String &operator +=(char value)
	{
		append(value);
		return *this;
	}

	bool operator ==(const String &other) const
	{
		return m_size == other.m_size
			&& (m_size == 0 || memcmp(c_str(), other.c_str(), m_size) == 0);
	}

	bool operator ==(const char *other) const
	{
		const uint32_t length = hsTextLength(other);
		return m_size == length && (length == 0 || memcmp(c_str(), other, length) == 0);
	}

	bool operator !=(const String &other) const
	{
		return !(*this == other);
	}

	bool operator !=(const char *other) const
	{
		return !(*this == other);
	}

	// First occurrence of needle, or kNotFound.
	int32_t find(const char *needle) const
	{
		const uint32_t needleLength = hsTextLength(needle);
		if (needleLength == 0)
		{
			return 0;
		}
		if (needleLength > m_size)
		{
			return -1;
		}
		for (uint32_t i = 0; i + needleLength <= m_size; i++)
		{
			if (memcmp(m_data + i, needle, needleLength) == 0)
			{
				return (int32_t)i;
			}
		}
		return -1;
	}

	// Last occurrence of needle, or kNotFound.
	int32_t rfind(const char *needle) const
	{
		const uint32_t needleLength = hsTextLength(needle);
		if (needleLength > m_size)
		{
			return -1;
		}
		if (needleLength == 0)
		{
			return (int32_t)m_size;
		}
		for (int32_t i = (int32_t)(m_size - needleLength); i >= 0; i--)
		{
			if (memcmp(m_data + i, needle, needleLength) == 0)
			{
				return i;
			}
		}
		return -1;
	}

	String substr(uint32_t offset, uint32_t length) const
	{
		if (offset >= m_size)
		{
			return String();
		}
		if (offset + length > m_size)
		{
			length = m_size - offset;
		}
		return String(m_data + offset, length);
	}

private:

	bool ensureCapacity(uint32_t capacity)
	{
		if (capacity <= m_capacity)
		{
			return true;
		}
		return grow(capacity);
	}

	bool grow(uint32_t capacity)
	{
		uint32_t newCapacity = m_capacity != 0 ? m_capacity : 32;
		while (newCapacity < capacity)
		{
			uint32_t grown = newCapacity + (newCapacity >> 1);
			newCapacity = grown > newCapacity ? grown : capacity;
		}
		char *data = (char *)hsRealloc(m_data, newCapacity);
		if (data == 0)
		{
			return false;
		}
		m_data = data;
		m_capacity = newCapacity;
		if (m_size == 0)
		{
			m_data[0] = '\0';
		}
		return true;
	}

	char *m_data;
	uint32_t m_size;
	uint32_t m_capacity;
};

inline String operator +(const String &lhs, const String &rhs)
{
	String result(lhs);
	result += rhs;
	return result;
}

inline String operator +(const String &lhs, const char *rhs)
{
	String result(lhs);
	result += rhs;
	return result;
}

inline String operator +(const char *lhs, const String &rhs)
{
	String result(lhs);
	result += rhs;
	return result;
}

inline String operator +(const String &lhs, char rhs)
{
	String result(lhs);
	result += rhs;
	return result;
}

// Decimal (base 10) representation of a signed 64-bit value.
inline String intToString(int64_t value)
{
	char buffer[32];
	uint32_t length = 0;
	const bool negative = value < 0;
	uint64_t magnitude = negative ? (uint64_t)(-(value + 1)) + 1u : (uint64_t)value;
	do
	{
		buffer[length++] = (char)('0' + (char)(magnitude % 10u));
		magnitude /= 10u;
	} while (magnitude != 0);
	if (negative)
	{
		buffer[length++] = '-';
	}
	String result;
	result.reserve(length + 1);
	for (uint32_t i = 0; i < length; i++)
	{
		result.append(buffer[length - 1 - i]);
	}
	return result;
}

inline String uintToString(uint32_t value)
{
	return intToString((int64_t)value);
}

// ---------------------------------------------------------------------------
// TextBuffer - growable mutable char buffer (VitaGL glsl_buffer replacement)
// ---------------------------------------------------------------------------

class TextBuffer
{
public:

	TextBuffer() :
		m_data(0),
		m_len(0),
		m_capacity(0)
	{
	}

	~TextBuffer()
	{
		release();
	}

	void reset()
	{
		m_len = 0;
		if (m_data != 0)
		{
			m_data[0] = '\0';
		}
	}

	void reserve(uint32_t needed)
	{
		if (needed <= m_capacity)
		{
			return;
		}
		uint32_t capacity = m_capacity != 0 ? m_capacity : 4096;
		while (capacity < needed)
		{
			const uint32_t grown = capacity + (capacity >> 1);
			capacity = grown > capacity ? grown : needed;
		}
		char *data = (char *)hsRealloc(m_data, capacity);
		if (data == 0)
		{
			return;
		}
		m_data = data;
		m_capacity = capacity;
		if (m_len == 0)
		{
			m_data[0] = '\0';
		}
	}

	void append(const char *source, uint32_t length)
	{
		if (source == 0 || length == 0)
		{
			return;
		}
		reserve(m_len + length + 1);
		memmove(m_data + m_len, source, length);
		m_len += length;
		m_data[m_len] = '\0';
	}

	void init(const char *source, uint32_t length, uint32_t padding)
	{
		reset();
		reserve(length + padding + 1);
		if (m_data == 0)
		{
			return;
		}
		if (source != 0 && length != 0)
		{
			memcpy(m_data, source, length);
		}
		m_len = length;
		m_data[length] = '\0';
	}

	void replace(uint32_t offset, uint32_t removedLength, const char *replacement,
		uint32_t replacementLength)
	{
		if (m_data == 0 || offset + removedLength > m_len)
		{
			return;
		}
		const uint32_t tail = offset + removedLength;
		const uint32_t newLength = m_len - removedLength + replacementLength;
		reserve(newLength + 1);
		if (m_data == 0)
		{
			return;
		}
		memmove(m_data + offset + replacementLength, m_data + tail, m_len - tail + 1);
		if (replacementLength != 0 && replacement != 0)
		{
			memcpy(m_data + offset, replacement, replacementLength);
		}
		m_len = newLength;
		m_data[m_len] = '\0';
	}

	void release()
	{
		if (m_data != 0)
		{
			hsFree(m_data);
		}
		m_data = 0;
		m_len = 0;
		m_capacity = 0;
	}

	void swap(TextBuffer &other)
	{
		char *data = m_data;
		const uint32_t length = m_len;
		const uint32_t capacity = m_capacity;
		m_data = other.m_data;
		m_len = other.m_len;
		m_capacity = other.m_capacity;
		other.m_data = data;
		other.m_len = length;
		other.m_capacity = capacity;
	}

	char *data()
	{
		return m_data != 0 ? m_data : (char *)"";
	}

	const char *data() const
	{
		return m_data != 0 ? m_data : "";
	}

	uint32_t size() const
	{
		return m_len;
	}

	bool empty() const
	{
		return m_len == 0;
	}

	String toString() const
	{
		return String(data(), m_len);
	}

private:

	TextBuffer(const TextBuffer &);
	TextBuffer &operator =(const TextBuffer &);

	char *m_data;
	uint32_t m_len;
	uint32_t m_capacity;
};

// ---------------------------------------------------------------------------
// Vector<T>
// ---------------------------------------------------------------------------

template <typename T>
class Vector
{
public:

	Vector() :
		m_data(0),
		m_size(0),
		m_capacity(0)
	{
	}

	Vector(const Vector &other) :
		m_data(0),
		m_size(0),
		m_capacity(0)
	{
		reserve(other.m_size);
		for (uint32_t i = 0; i < other.m_size; i++)
		{
			new (&m_data[i]) T(other.m_data[i]);
		}
		m_size = other.m_size;
	}

	~Vector()
	{
		clear();
		hsFree(m_data);
		m_data = 0;
	}

	Vector &operator =(const Vector &other)
	{
		if (this == &other)
		{
			return *this;
		}
		clear();
		reserve(other.m_size);
		for (uint32_t i = 0; i < other.m_size; i++)
		{
			new (&m_data[i]) T(other.m_data[i]);
		}
		m_size = other.m_size;
		return *this;
	}

	void push_back(const T &value)
	{
		if (m_size == m_capacity)
		{
			reserve(m_capacity == 0 ? 8 : m_capacity + (m_capacity >> 1) + 1);
		}
		new (&m_data[m_size]) T(value);
		m_size++;
	}

	void pop_back()
	{
		if (m_size == 0)
		{
			return;
		}
		m_size--;
		m_data[m_size].~T();
	}

	T &back()
	{
		return m_data[m_size - 1];
	}

	const T &back() const
	{
		return m_data[m_size - 1];
	}

	T &front()
	{
		return m_data[0];
	}

	const T &front() const
	{
		return m_data[0];
	}

	void clear()
	{
		for (uint32_t i = 0; i < m_size; i++)
		{
			m_data[i].~T();
		}
		m_size = 0;
	}

	void reserve(uint32_t capacity)
	{
		if (capacity <= m_capacity)
		{
			return;
		}
		T *data = (T *)hsAlloc(capacity * (uint32_t)sizeof(T));
		if (data == 0)
		{
			return;
		}
		for (uint32_t i = 0; i < m_size; i++)
		{
			new (&data[i]) T(m_data[i]);
			m_data[i].~T();
		}
		hsFree(m_data);
		m_data = data;
		m_capacity = capacity;
	}

	uint32_t size() const
	{
		return m_size;
	}

	bool empty() const
	{
		return m_size == 0;
	}

	uint32_t capacity() const
	{
		return m_capacity;
	}

	T &operator [](uint32_t index)
	{
		return m_data[index];
	}

	const T &operator [](uint32_t index) const
	{
		return m_data[index];
	}

	T *begin()
	{
		return m_data;
	}

	T *end()
	{
		return m_data + m_size;
	}

	const T *begin() const
	{
		return m_data;
	}

	const T *end() const
	{
		return m_data + m_size;
	}

private:

	T *m_data;
	uint32_t m_size;
	uint32_t m_capacity;
};

// ---------------------------------------------------------------------------
// List<T> - doubly linked, iterator stable (required by macro expansion).
// ---------------------------------------------------------------------------

template <typename T>
class List
{
public:

	struct Node
	{
		Node *m_prev;
		Node *m_next;
		uint32_t m_isLinked;
		T m_value;
	};

	class Iterator
	{
	public:

		Iterator() :
			m_node(0)
		{
		}

		explicit Iterator(Node *node) :
			m_node(node)
		{
		}

		T &operator *() const
		{
			return m_node->m_value;
		}

		T *operator ->() const
		{
			return &m_node->m_value;
		}

		Iterator &operator ++()
		{
			m_node = m_node->m_next;
			return *this;
		}

		Iterator operator ++(int)
		{
			Iterator result = *this;
			m_node = m_node->m_next;
			return result;
		}

		Iterator &operator --()
		{
			m_node = m_node->m_prev;
			return *this;
		}

		Iterator operator --(int)
		{
			Iterator result = *this;
			m_node = m_node->m_prev;
			return result;
		}

		bool operator ==(const Iterator &other) const
		{
			return m_node == other.m_node;
		}

		bool operator !=(const Iterator &other) const
		{
			return m_node != other.m_node;
		}

		Node *getNode() const
		{
			return m_node;
		}

	private:

		Node *m_node;
	};

	class ConstIterator
	{
	public:

		ConstIterator() :
			m_node(0)
		{
		}

		explicit ConstIterator(const Node *node) :
			m_node(node)
		{
		}

		const T &operator *() const
		{
			return m_node->m_value;
		}

		const T *operator ->() const
		{
			return &m_node->m_value;
		}

		ConstIterator &operator ++()
		{
			m_node = m_node->m_next;
			return *this;
		}

		ConstIterator operator ++(int)
		{
			ConstIterator result = *this;
			m_node = m_node->m_next;
			return result;
		}

		bool operator ==(const ConstIterator &other) const
		{
			return m_node == other.m_node;
		}

		bool operator !=(const ConstIterator &other) const
		{
			return m_node != other.m_node;
		}

	private:

		const Node *m_node;
	};

	List() :
		m_head(0),
		m_tail(0),
		m_size(0)
	{
	}

	List(const List &other) :
		m_head(0),
		m_tail(0),
		m_size(0)
	{
		for (Node *node = other.m_head; node != 0; node = node->m_next)
		{
			push_back(node->m_value);
		}
	}

	~List()
	{
		clear();
	}

	List &operator =(const List &other)
	{
		if (this == &other)
		{
			return *this;
		}
		clear();
		for (Node *node = other.m_head; node != 0; node = node->m_next)
		{
			push_back(node->m_value);
		}
		return *this;
	}

	void push_back(const T &value)
	{
		Node *node = createNode(value);
		if (node == 0)
		{
			return;
		}
		node->m_prev = m_tail;
		node->m_next = 0;
		node->m_isLinked = 1;
		if (m_tail != 0)
		{
			m_tail->m_next = node;
		}
		else
		{
			m_head = node;
		}
		m_tail = node;
		m_size++;
	}

	// Inserts value before position (end() appends).
	Iterator insert(Iterator position, const T &value)
	{
		if (position == end())
		{
			push_back(value);
			return Iterator(m_tail);
		}
		Node *next = position.getNode();
		Node *node = createNode(value);
		if (node == 0)
		{
			return Iterator(next);
		}
		node->m_next = next;
		node->m_prev = next->m_prev;
		node->m_isLinked = 1;
		if (next->m_prev != 0)
		{
			next->m_prev->m_next = node;
		}
		else
		{
			m_head = node;
		}
		next->m_prev = node;
		m_size++;
		return Iterator(node);
	}

	// Erases [first, last). Iterators to last and beyond stay valid.
	Iterator eraseRange(Iterator first, Iterator last)
	{
		Node *node = first.getNode();
		while (node != 0 && node != last.getNode())
		{
			Node *next = node->m_next;
			unlink(node);
			node = next;
		}
		return last;
	}

	Iterator erase(Iterator position)
	{
		Node *node = position.getNode();
		if (node == 0)
		{
			return end();
		}
		Node *next = node->m_next;
		unlink(node);
		return Iterator(next);
	}

	void clear()
	{
		Node *node = m_head;
		while (node != 0)
		{
			Node *next = node->m_next;
			node->m_value.~T();
			hsFree(node);
			node = next;
		}
		m_head = 0;
		m_tail = 0;
		m_size = 0;
	}

	T &front()
	{
		return m_head->m_value;
	}

	const T &front() const
	{
		return m_head->m_value;
	}

	T &back()
	{
		return m_tail->m_value;
	}

	const T &back() const
	{
		return m_tail->m_value;
	}

	uint32_t size() const
	{
		return m_size;
	}

	bool empty() const
	{
		return m_size == 0;
	}

	Iterator begin()
	{
		return Iterator(m_head);
	}

	Iterator end()
	{
		return Iterator(0);
	}

	ConstIterator begin() const
	{
		return ConstIterator(m_head);
	}

	ConstIterator end() const
	{
		return ConstIterator(0);
	}

private:

	Node *createNode(const T &value)
	{
		Node *node = (Node *)hsAlloc((uint32_t)sizeof(Node));
		if (node == 0)
		{
			return 0;
		}
		new (&node->m_value) T(value);
		node->m_prev = 0;
		node->m_next = 0;
		node->m_isLinked = 0;
		return node;
	}

	void unlink(Node *node)
	{
		if (node->m_prev != 0)
		{
			node->m_prev->m_next = node->m_next;
		}
		else
		{
			m_head = node->m_next;
		}
		if (node->m_next != 0)
		{
			node->m_next->m_prev = node->m_prev;
		}
		else
		{
			m_tail = node->m_prev;
		}
		m_size--;
		node->m_value.~T();
		hsFree(node);
	}

	Node *m_head;
	Node *m_tail;
	uint32_t m_size;
};

// ---------------------------------------------------------------------------
// HashMap<T> - string keyed open addressing map (std::map subset used by the port).
// Empty slots are tracked by the iterator chain, so iteration order is insertion
// order (the ported code never observes map order except in debug output).
// ---------------------------------------------------------------------------

template <typename T>
class HashMap
{
public:

	HashMap() :
		m_entries(0),
		m_capacity(0),
		m_count(0),
		m_deleted(0)
	{
	}

	HashMap(const HashMap &other) :
		m_entries(0),
		m_capacity(0),
		m_count(0),
		m_deleted(0)
	{
		*this = other;
	}

	~HashMap()
	{
		clear();
		hsFree(m_entries);
	}

	HashMap &operator =(const HashMap &other)
	{
		if (this == &other)
		{
			return *this;
		}
		clear();
		for (uint32_t slot = 0; slot < other.m_capacity; slot++)
		{
			const Entry &entry = other.m_entries[slot];
			if (entry.m_state == kStateUsed)
			{
				set(entry.m_key.c_str(), entry.m_value);
			}
		}
		return *this;
	}

	T *find(const char *key)
	{
		return findSlot(key);
	}

	const T *find(const char *key) const
	{
		const Entry *entry = findEntry(key);
		return entry != 0 ? &entry->m_value : 0;
	}

	T *find(const String &key)
	{
		return findSlot(key.c_str());
	}

	bool contains(const char *key) const
	{
		return findEntry(key) != 0;
	}

	void set(const char *key, const T &value)
	{
		Entry *entry = findSlotEntry(key);
		if (entry == 0)
		{
			return;
		}
		if (entry->m_state != kStateUsed)
		{
			if (entry->m_state == kStateDeleted)
			{
				m_deleted--;
			}
			entry->m_state = kStateUsed;
			entry->m_hash = hsHash(key, hsTextLength(key));
			entry->m_key = key;
			m_count++;
		}
		entry->m_value = value;
	}

	void set(const String &key, const T &value)
	{
		set(key.c_str(), value);
	}

	// Returns the value slot for key, inserting a default constructed value.
	T &getOrCreate(const char *key)
	{
		Entry *entry = findSlotEntry(key);
		if (entry == 0)
		{
			return s_defaultValue;
		}
		if (entry->m_state != kStateUsed)
		{
			if (entry->m_state == kStateDeleted)
			{
				m_deleted--;
			}
			entry->m_state = kStateUsed;
			entry->m_hash = hsHash(key, hsTextLength(key));
			entry->m_key = key;
			new (&entry->m_value) T();
			m_count++;
		}
		return entry->m_value;
	}

	void eraseKey(const char *key)
	{
		uint32_t slot = 0;
		if (!locate(key, &slot))
		{
			return;
		}
		Entry *entry = &m_entries[slot];
		entry->m_state = kStateDeleted;
		entry->m_key.clear();
		entry->m_value.~T();
		new (&entry->m_value) T();
		m_count--;
		m_deleted++;
	}

	uint32_t size() const
	{
		return m_count;
	}

	bool empty() const
	{
		return m_count == 0;
	}

	void clear()
	{
		if (m_entries == 0)
		{
			return;
		}
		for (uint32_t slot = 0; slot < m_capacity; slot++)
		{
			Entry &entry = m_entries[slot];
			if (entry.m_state == kStateUsed)
			{
				entry.m_key.clear();
				entry.m_value.~T();
				new (&entry.m_value) T();
			}
			entry.m_state = kStateFree;
		}
		m_count = 0;
		m_deleted = 0;
	}

private:

	enum EntryState
	{
		// Deleted slots must not terminate probe chains (erase + lookup of a later
		// insert in the same chain), so probe loops stop only at kStateFree.
		kStateFree = 0,
		kStateUsed = 1,
		kStateDeleted = 2
	};

	struct Entry
	{
		uint32_t m_hash;
		uint32_t m_state;
		String m_key;
		T m_value;
	};

	static const uint32_t kMinCapacity = 16;

	void rehash(uint32_t capacity)
	{
		Entry *oldEntries = m_entries;
		const uint32_t oldCapacity = m_capacity;
		Entry *newEntries = (Entry *)hsAlloc(capacity * (uint32_t)sizeof(Entry));
		if (newEntries == 0)
		{
			return;
		}
		m_entries = newEntries;
		m_capacity = capacity;
		for (uint32_t i = 0; i < capacity; i++)
		{
			m_entries[i].m_hash = 0;
			m_entries[i].m_state = kStateFree;
			new (&m_entries[i].m_key) String();
			new (&m_entries[i].m_value) T();
		}
		m_count = 0;
		m_deleted = 0;
		if (oldEntries != 0)
		{
			for (uint32_t slot = 0; slot < oldCapacity; slot++)
			{
				Entry &entry = oldEntries[slot];
				if (entry.m_state == kStateUsed)
				{
					set(entry.m_key.c_str(), entry.m_value);
				}
			}
			for (uint32_t slot = 0; slot < oldCapacity; slot++)
			{
				oldEntries[slot].m_key.~String();
				oldEntries[slot].m_value.~T();
			}
			hsFree(oldEntries);
		}
	}

	void ensureCapacity()
	{
		if (m_capacity == 0)
		{
			rehash(kMinCapacity);
			return;
		}
		if ((m_count + m_deleted + 1u) * 4u >= m_capacity * 3u)
		{
			rehash(m_capacity * 2u);
		}
	}

	static uint32_t slotIndex(uint32_t hash, uint32_t capacity)
	{
		return hash & (capacity - 1u);
	}

	// Returns the used entry for key, or the slot a new entry should be inserted into
	// (state is kStateFree or kStateDeleted in that case). Null when the table is full.
	Entry *findSlotEntry(const char *key)
	{
		ensureCapacity();
		if (m_capacity == 0 || key == 0)
		{
			return 0;
		}
		const uint32_t length = hsTextLength(key);
		const uint32_t hash = hsHash(key, length);
		uint32_t slot = slotIndex(hash, m_capacity);
		Entry *insertion = 0;
		uint32_t probes = 0;
		while (probes < m_capacity)
		{
			Entry &entry = m_entries[slot];
			if (entry.m_state == kStateFree)
			{
				return insertion != 0 ? insertion : &entry;
			}
			if (entry.m_state == kStateDeleted)
			{
				if (insertion == 0)
				{
					insertion = &entry;
				}
			}
			else if (entry.m_hash == hash && entry.m_key.size() == length
				&& memcmp(entry.m_key.c_str(), key, length) == 0)
			{
				return &entry;
			}
			slot = (slot + 1u) & (m_capacity - 1u);
			probes++;
		}
		return insertion;
	}

	T *findSlot(const char *key)
	{
		Entry *entry = findSlotEntry(key);
		if (entry == 0 || entry->m_state != kStateUsed)
		{
			return 0;
		}
		return &entry->m_value;
	}

	const Entry *findEntry(const char *key) const
	{
		if (m_capacity == 0 || key == 0)
		{
			return 0;
		}
		const uint32_t length = hsTextLength(key);
		const uint32_t hash = hsHash(key, length);
		uint32_t slot = slotIndex(hash, m_capacity);
		uint32_t probes = 0;
		while (probes < m_capacity)
		{
			const Entry &entry = m_entries[slot];
			if (entry.m_state == kStateFree)
			{
				return 0;
			}
			if (entry.m_state == kStateUsed && entry.m_hash == hash
				&& entry.m_key.size() == length
				&& memcmp(entry.m_key.c_str(), key, length) == 0)
			{
				return &entry;
			}
			slot = (slot + 1u) & (m_capacity - 1u);
			probes++;
		}
		return 0;
	}

	bool locate(const char *key, uint32_t *outSlot) const
	{
		if (m_capacity == 0 || key == 0)
		{
			return false;
		}
		const uint32_t length = hsTextLength(key);
		const uint32_t hash = hsHash(key, length);
		uint32_t slot = slotIndex(hash, m_capacity);
		uint32_t probes = 0;
		while (probes < m_capacity)
		{
			const Entry &entry = m_entries[slot];
			if (entry.m_state == kStateFree)
			{
				return false;
			}
			if (entry.m_state == kStateUsed && entry.m_hash == hash
				&& entry.m_key.size() == length
				&& memcmp(entry.m_key.c_str(), key, length) == 0)
			{
				*outSlot = slot;
				return true;
			}
			slot = (slot + 1u) & (m_capacity - 1u);
			probes++;
		}
		return false;
	}

	Entry *m_entries;
	uint32_t m_capacity;
	uint32_t m_count;
	uint32_t m_deleted;
	static T s_defaultValue;
};

template <typename T>
T HashMap<T>::s_defaultValue = T();

// ---------------------------------------------------------------------------
// Character helpers (the ports avoid locale dependent <ctype.h> macros on purpose:
// GLSL is ASCII only and VitaGL's behavior used the C locale).
// ---------------------------------------------------------------------------

inline bool hsIsSpace(char value)
{
	return value == ' ' || value == '\t' || value == '\v' || value == '\f' || value == '\r'
		|| value == '\n';
}

inline bool hsIsDigit(char value)
{
	return value >= '0' && value <= '9';
}

inline bool hsIsAlpha(char value)
{
	return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z');
}

inline bool hsIsAlnum(char value)
{
	return hsIsAlpha(value) || hsIsDigit(value);
}

inline char hsToUpper(char value)
{
	if (value >= 'a' && value <= 'z')
	{
		return (char)(value - 'a' + 'A');
	}
	return value;
}

inline char hsToLower(char value)
{
	if (value >= 'A' && value <= 'Z')
	{
		return (char)(value - 'A' + 'a');
	}
	return value;
}

// Pointer to first needle occurrence in haystack (null terminated), or null.
inline char *hsFindText(char *haystack, const char *needle)
{
	if (haystack == 0 || needle == 0)
	{
		return 0;
	}
	const uint32_t needleLength = hsTextLength(needle);
	if (needleLength == 0)
	{
		return haystack;
	}
	for (char *cursor = haystack; *cursor != '\0'; cursor++)
	{
		if (strncmp(cursor, needle, needleLength) == 0)
		{
			return cursor;
		}
	}
	return 0;
}

inline const char *hsFindText(const char *haystack, const char *needle)
{
	return hsFindText(const_cast<char *>(haystack), needle);
}

// Case insensitive variant (replacement for GNU strcasestr used by VitaGL).
inline char *hsFindTextIgnoreCase(char *haystack, const char *needle)
{
	if (haystack == 0 || needle == 0)
	{
		return 0;
	}
	const uint32_t needleLength = hsTextLength(needle);
	if (needleLength == 0)
	{
		return haystack;
	}
	for (char *cursor = haystack; *cursor != '\0'; cursor++)
	{
		uint32_t i = 0;
		while (i < needleLength && cursor[i] != '\0'
			&& hsToLower(cursor[i]) == hsToLower(needle[i]))
		{
			i++;
		}
		if (i == needleLength)
		{
			return cursor;
		}
	}
	return 0;
}

inline const char *hsFindTextIgnoreCase(const char *haystack, const char *needle)
{
	return hsFindTextIgnoreCase(const_cast<char *>(haystack), needle);
}

} // namespace shader
} // namespace sgxl

#endif // SGXL_SHADERS_TRANSLATOR_SHADER_TEXT_H
