import QtQuick
import "."

Column {
    id: e
    property string icon
    property string title
    property string text
    spacing: 10
    width: 360
    opacity: visible ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: Theme.normal } }

    Rectangle {
        anchors.horizontalCenter: parent.horizontalCenter
        width: 64; height: 64; radius: 32
        color: Theme.accentSoft
        Icon { anchors.centerIn: parent; name: e.icon; size: 30; color: Theme.accent; stroke: 1.5 }
    }
    Text {
        width: parent.width
        horizontalAlignment: Text.AlignHCenter
        text: e.title
        font.family: Theme.font; font.pixelSize: 15; font.weight: Font.DemiBold
        color: Theme.text
    }
    Text {
        width: parent.width
        horizontalAlignment: Text.AlignHCenter
        wrapMode: Text.WordWrap
        text: e.text
        font.family: Theme.font; font.pixelSize: 13
        color: Theme.secondary
        lineHeight: 1.2
    }
}
