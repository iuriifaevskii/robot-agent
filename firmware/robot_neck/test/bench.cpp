// Pipe the calibration CLI through the actual sketch with a virtual clock.
#include <iostream>
#include "../robot_neck.ino"

int main() {
  setup();
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line[0] == '@') {
      int duration = std::stoi(line.substr(1));
      for (int i = 0; i < duration; ++i) loop();
      std::cout << "ok\n";
    } else {
      Serial.reply.clear();
      Serial.input = line + "\n";
      while (Serial.available()) loop();
      std::cout << (Serial.reply.empty() ? "-\n" : Serial.reply);
    }
    std::cout.flush();
  }
}
