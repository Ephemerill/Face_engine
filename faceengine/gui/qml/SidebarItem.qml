import QtQuick
import "."

Rectangle {
    id: it
    property string text
    property string icon
    property int badge: 0
    property bool selected: false
    property bool highlight: false
    signal clicked()
    height: 30
    radius: 7
    color: selected ? Theme.selection : (ma.containsMouse ? Theme.hover : "transparent")
    Behavior on color { ColorAnimation { duration: Theme.fast } }

    Row {
        anchors.left: parent.left
        anchors.leftMargin: 9
        anchors.verticalCenter: parent.verticalCenter
        spacing: 9
        Icon {
            name: it.icon
            size: 18
            color: Theme.accent
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            text: it.text
            anchors.verticalCenter: parent.verticalCenter
            font.family: Theme.font
            font.pixelSize: 13
            font.weight: it.selected ? Font.DemiBold : Font.Normal
            color: Theme.text
        }
    }
    Rectangle {
        visible: it.badge > 0
        anchors.right: parent.right
        anchors.rightMargin: 8
        anchors.verticalCenter: parent.verticalCenter
        height: 18
        width: Math.max(18, bt.implicitWidth + 10)
        radius: 9
        color: it.highlight ? Theme.accent : "transparent"
        Text {
            id: bt
            anchors.centerIn: parent
            text: it.badge
            font.family: Theme.font
            font.pixelSize: 11
            font.weight: Font.DemiBold
            color: it.highlight ? "white" : Theme.secondary
        }
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        onClicked: it.clicked()
    }
}
