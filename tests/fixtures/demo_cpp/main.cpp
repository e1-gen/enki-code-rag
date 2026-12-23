#include "header.h"

int global_helper(int x) {
  return x * 2;
}

int Widget::size() {
  return 4;
}

void Widget::draw() {
  int s = size();
}

int main() {
  Widget w;
  int v = global_helper(3);
  w.draw();
  return v;
}